"""PCSE leaf pathways used to rescore the published potato runs.

The nitrogen index and the allocation modifier follow the case-study comparison.
PCSE 6.1 owns the crop state. This module does not run a trial by itself.
"""
from contextlib import nullcontext
import inspect
from math import exp
import textwrap
from unittest.mock import patch

def nitrogen_index(values, params):
    dvs, wlv, wst, nlv, nst = values
    mass = wlv + wst
    if mass <= 0:
        return 1.0
    critical = params.NCRIT_FR * params.NMAXLV_TB(dvs) * (wlv + params.NMAXST_FR * wst)
    residual = params.NRESIDLV * wlv + params.NRESIDST * wst
    if critical <= residual:
        return 1.0
    return max(.001, min(1., (nlv + nst - residual) / (critical - residual)))


def test_pathway(wofost81, leaf_dynamics, prepare_states, parameter_sets, pathway, area_n_target=None,
                 use_potato_dilution=False, allocation_response=None):
    stock_leaf = wofost81.Leaf_Dynamics
    stock_partition = wofost81.Partitioning

    def potato_n_index(k):
        mass = k.WLV + k.WST + k.WSO
        # Ben Abdallah et al. (2016): hold the critical dilution curve
        # at its 1 t/ha value for very small crops.
        critical = .0537 * max(1., mass / 1000.)**(-.45)
        actual = k.NamountLV + k.NamountST + k.NamountSO
        return min(1., actual / (critical * mass)) if mass > 0 else 1.

    def plant_n_index(component):
        k = component.kiosk
        values = (k.DVS, k.WLV, k.WST, k.NamountLV, k.NamountST)
        params = parameter_sets[component._rice_variety]
        return potato_n_index(k) if use_potato_dilution else nitrogen_index(values, params)

    def stress_factor(component):
        return exp(-(1.0 - plant_n_index(component)))

    def substor_expansion(k):
        # Map SUBSTOR vegetative and tuber stages onto WOFOST DVS 0–1
        # and 1–2. Apply AGEFAC to potential new leaf area only.
        dvs = max(0., min(2., k.DVS))
        if dvs < .1 or k.WLV + k.WST <= 0.:
            return 1.
        critical = .045 - .005 * dvs if dvs < 1. else .04 - .01 * (dvs - 1.)
        actual = (k.NamountLV + k.NamountST) / (k.WLV + k.WST)
        minimum = critical - .02
        index = actual / critical if actual >= 1.1 * critical else min(1., (actual - minimum) / .02)
        return max(.1, min(1., .95 * index))

    def lintul_nni(k):
        # LINTUL3 vegetative index. Critical N is the Belgian potato dilution
        # curve, held at its 1 t/ha value while the crop is smaller than that.
        mass = k.WLV + k.WST
        if mass <= 0.:
            return 1.
        critical = .0537 * max(1., mass / 1000.)**(-.45)
        actual = (k.NamountLV + k.NamountST) / mass
        residual = .02
        if critical <= residual:
            return 1.
        return max(.001, min(1., (actual - residual) / (critical - residual)))

    def lintul_factor(k):
        # NSLA = NLAI = NLUE = 1, the LINTUL3 functional form.
        return exp(-(1. - lintul_nni(k)))

    def apsim_nfact(k):
        # APSIM: (actual - minimum) / (critical - minimum), bounded to 0–1.
        # Photosynthesis uses this factor. Expansion uses its square.
        mass = k.WLV + k.WST
        if mass <= 0.:
            return 1.
        critical = .0537 * max(1., mass / 1000.)**(-.45)
        actual = (k.NamountLV + k.NamountST) / mass
        if critical <= .02:
            return 1.
        return max(0., min(1., (actual - .02) / (critical - .02)))

    def apsim_expansion(k):
        nfact = apsim_nfact(k)
        return nfact * nfact

    # Scope the extra parameters to the relevant components and each crop.
    def with_variety(cls, variety):
        class VarietyComponent(cls):
            _rice_variety = variety
        return VarietyComponent

    def limit_new_leaf_area(k, s, r):
        area = r.GRLV * r.SLAT
        # Convert kg N/ha ground to g N/m2 ground, then divide by the
        # amount of N per m2 of leaf that the canopy is trying to maintain.
        nitrogen_supported_lai = k.NamountLV / 10.0 / area_n_target
        surviving_lai = s.LASUM * max(0.0, 1.0 - r.DRLV / s.WLV) if s.WLV > 0 else 0.0
        # Allow some dilution rather than making it impossible to form
        # any new leaf area while below the target.
        supported_growth = max(0.35 * area, nitrogen_supported_lai - surviving_lai)
        if r.GRLV > 0:
            r.SLAT = min(area, supported_growth) / r.GRLV

    patched_leaf = None
    if pathway in {"sla", "expansion", "area", "combined", "oryza", "substor", "lintul", "lintul_area", "apsim_growth"} or area_n_target is not None:
        source = textwrap.dedent(inspect.getsource(stock_leaf.__dict__["calc_rates"].f))
        replacements = {
            "r.SLAT = p.SLATB(k.DVS)": "r.SLAT = p.SLATB(k.DVS) * stress_factor(self)",
            "r.GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF": (
                "r.GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF"
                " * (1.0 if k.DVS < 0.2 and s.LAI < 0.75 else stress_factor(self))"
            ),
        }
        edits = {"sla": (0,), "expansion": (1,), "area": (0, 1), "combined": (0, 1)}
        for index, (old, new) in enumerate(replacements.items()):
            if index in edits.get(pathway, ()):
                if source.count(old) != 1:
                    raise ValueError(f"Unexpected PCSE leaf code for {old}")
                source = source.replace(old, new)
        if pathway == "oryza":
            token = "r.GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF"
            if source.count(token) != 1:
                raise ValueError("Unexpected PCSE potential leaf expansion code")
            source = source.replace(token, token + " * k.RFRGRL")
        if pathway == "substor":
            source = source.rstrip() + "\n    r.SLAT *= substor_expansion(k)\n"
        growth_replacements = {
            "lintul": "lintul_factor(k)",
            "lintul_area": "lintul_factor(k)",
            "apsim_growth": "apsim_expansion(k)",
        }
        if pathway in growth_replacements:
            factor = growth_replacements[pathway]
            for old, new in (
                ("r.SLAT = p.SLATB(k.DVS)", f"r.SLAT = p.SLATB(k.DVS) * {factor}"),
                ("r.GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF",
                 f"r.GLAIEX = s.LAIEXP * p.RGRLAI * DTEFF * {factor}"),
            ):
                if source.count(old) != 1:
                    raise ValueError(f"Unexpected PCSE leaf code for {old}")
                source = source.replace(old, new)
        if area_n_target is not None:
            source = source.rstrip() + "\n    limit_new_leaf_area(k, s, r)\n"
        namespace = dict(vars(leaf_dynamics), stress_factor=stress_factor, limit_new_leaf_area=limit_new_leaf_area,
                         substor_expansion=substor_expansion, lintul_factor=lintul_factor,
                         apsim_expansion=apsim_expansion)
        exec(compile(source, "<NLEAF diagnostic>", "exec"), namespace)
        patched_leaf = type("NLeafDynamics", (stock_leaf,), {"calc_rates": namespace["calc_rates"]})

    class NLeafPartition(stock_partition):
        @prepare_states
        def calc_rates(self, day, drv):
            factors = super().calc_rates(day, drv)
            if factors.FL <= 0. or factors.FS + factors.FO <= 0.:
                return factors
            modifier = (stress_factor(self) if allocation_response is None
                        else allocation_response(1.0 - plant_n_index(self), self.kiosk.DVS))
            leaf = factors.FL * modifier
            other_scale = 1. + (factors.FL - leaf) / (factors.FS + factors.FO)
            states = self.states
            states.FL, states.FS, states.FO = leaf, factors.FS * other_scale, factors.FO * other_scale
            states.PF = type(factors)(states.FR, states.FL, states.FS, states.FO)
            self._check_partitioning()
            return states.PF

    class DaisyPartition(stock_partition):
        @prepare_states
        def calc_rates(self, day, drv):
            factors = super().calc_rates(day, drv)
            # Daisy's 0.30 stress trigger mapped to 1 - NNI and to
            # the WOFOST post-tuber-initiation DVS scale.
            if self.kiosk.DVS < 1. or potato_n_index(self.kiosk) >= .7:
                return factors
            states = self.states
            states.FL, states.FS, states.FO = 0., 0., 1.
            states.PF = type(factors)(states.FR, states.FL, states.FS, states.FO)
            self._check_partitioning()
            return states.PF

    def photo_factor(k):
        if pathway == "lintul":
            return lintul_factor(k)
        if pathway == "apsim_growth":
            return apsim_nfact(k)
        return 1.

    class NAssimilation(wofost81.Assimilation):
        def __call__(self, day, drv):
            # LINTUL multiplies growth by exp(-NLUE*(1-NNI)).
            # APSIM multiplies photosynthesis by nfact, not by nfact squared.
            return super().__call__(day, drv) * photo_factor(self.kiosk)

    def context(site, year, cultivar, treatment):
        replacements = {}
        if patched_leaf:
            replacements["Leaf_Dynamics"] = with_variety(patched_leaf, cultivar)
        if pathway in {"allocation", "combined"}:
            replacements["Partitioning"] = with_variety(NLeafPartition, cultivar)
        elif pathway == "daisy":
            replacements["Partitioning"] = DaisyPartition
        if pathway in {"lintul", "apsim_growth"}:
            replacements["Assimilation"] = NAssimilation
        return patch.multiple(wofost81, **replacements) if replacements else nullcontext()

    return context
