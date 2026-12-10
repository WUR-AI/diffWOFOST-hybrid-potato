Herman Berghuijs, December 7 2026

The script generated wrong agromanagement files, because of a typo in the file raw_files/Fertilization.xlsx. I have corrected this mistake and generated the corrected AgroManagement files again. This folder contains the corrected files and the communication with Michiel Kallenberg made us aware of this issue.

--------------------------------------------------------
Beste Michiel,

Bedankt voor je bevindingen.

Punt 1: Ik heb gekeken in mijn script dat de agromanagement bestanden genereerde en de invoer die dit script gebruikt. Het blijkt dat het script per combinatie van jaar, variëteit, behandeling, en locatie een rij uit een tabel inlas en deze rij als invoer gebruikt om het irrigatie regime en het bemestingsregime te bepalen. Ik heb in het invoerbestand gezien dat er, alleen voor Markies in 2020, een spelfout in de naam van de variëteit stond ("Markes" in plaats van "Markies"). Dit heeft er toe geleid dat er dat er voor Markies in 2020 geen N toedieningen in de invoertabel werden gevonden. Mijn excuses voor deze fout. En knap dat jij, misschien met hulp van AI, dit hebt kunnen vinden en bedankt dat je ons hierop hebt gewezen! Ik heb het script opnieuw gedraaid en opnieuw AgroManagement bestanden gegenereerd. Je kunt ze in de bijlage vinden.

Punt 2: Het is goed mogelijk dat N stress weinig invloed heeft op de LAI, zelfs als het wel invloed heeft op de eindopbrengst. Als N stress laat in het seizoen optreedt, dan worden er al bijna geen nieuwe bladeren meer aangemaakt. En daarom heeft de N stress ook weinig invloed op de LAI. N stress zorgt aan de andere kan wel voor lageN concentraties in het blad wat invloed kan hebben op de total droge stof productie, die laat in het seizoen voornamelijk uit knollen bestaat.

Punt 3: Ik verwacht inderdaad niet dat het omwisselen van NO3-N en NH4-N concentraties veel invloed heeft op de gesimuleerde uitkomsten, zowel omdat de hoeveelheden N in regenwater relatief klein zijn ten opzichte van andere bronnen van N als dat de totale hoeveelheid N in het regenwater nog steeds klopt. 

Groeten,

Herman


________________________________________
From: Kallenberg, Michiel <michiel.kallenberg@wur.nl>
Sent: Monday, December 7, 2026 1:16 PM
To: Berghuijs, Herman <herman.berghuijs@wur.nl>; Wit, Allard de <allard.dewit@wur.nl>
Cc: Bree, Ron van <ron.vanbree@wur.nl>
Subject: Re: Reproduceren calibratie op de ten Den set (Field Crop Research)


Hoi Herman en Allard,

Bedankt voor de snelle reactie. Ik ben er mee aan de slag gegaan (weer met hulp van wat AI agents).

Nog een paar bevindingen/vragen die ik graag even wil noemen:
N-giften voor Markies, Lelystad 2020. In de aangeleverde bestanden voor N1 en N2 zie ik bij beide irrigatieregimes geen apply_n_snomin-events. Ten Den et al. vermelden voor deze treatments 85 en 320 kg N/ha. Ook in Tabellen S1 en S2 zijn de gesimuleerde opbrengst en de hoeveelheid N in de knollen voor W2N0 en W2N2 gelijk. Kloppen de N-applications niet in de dataset van Tamara?
Het viel me op dat de gesimuleerde LAI en knolopbrengst nauwelijks reageren op hogere N-giften, terwijl de field-data wel een response laat zien.  Dat sluit aan bij jullie observatie dat WOFOST de LAI sterker overschat bij lage dan bij hoge N-giften. (Ook nadat we de gedocumenteerde N-giften voor Markies 2020 hebben toegevoegd, neemt vooral de hoeveelheid N in de knollen toe, terwijl de LAI vrijwel gelijk blijft.)
Dit zouden we eventueel kunnen gebruiken om delen van de N-response te vervangen door een neural network. Dit vooral ter illustratie. Ik ga even wat dingen proberen.
[niet echt belangrijk] Ammonium en nitraat in regenwater. Met de RIVM-kaarten en de neerslag uit jullie weerbestanden komt "mijn AI agent" voor Vredepeel 2020 op 4,23 mg N/L voor ammonium en 0,96 mg N/L voor nitraat. In de sitebestanden staan die waarden onder de omgekeerde variabelen. Hetzelfde patroon zie ik in de andere drie locatie-jaarcombinaties. Wellicht is hier iets verwisseld. Overigens heeft dit vrijwel geen effect op opbrengst of netto mineralisatie.


Nogmaals bedankt voor jullie reactie. Wellicht kan je nog even je licht schijnen over de N-applications voor Markies, Lelystad 2020.

groeten,
Michiel

Michiel Kallenberg l Researcher
E: michiel.kallenberg@wur.nl
Artificial Intelligence
Wageningen University & Research
PO Box 16 | 6700 AA | Wageningen
Wageningen Campus l Building 107 (Radix)


________________________________________
From: Berghuijs, Herman <herman.berghuijs@wur.nl>
Sent: 07 December 2026 10:28
To: Wit, Allard de <allard.dewit@wur.nl>; Kallenberg, Michiel <michiel.kallenberg@wur.nl>
Cc: Bree, Ron van <ron.vanbree@wur.nl>
Subject: Re: Reproduceren calibratie op de ten Den set (Field Crop Research)
 
Dag allen,

Allard heeft gelijk dat ik de parametrisatie van de bodem heb moeten aanpassen, omdat er zelfs in de onbemeste behandelingen soms wel meer dan 100 kg N ha-1 in de knollen zat op de oogstdatum. Dit kon niet worden verklaard met de standaardbodemparameters.

In de bijlage kunnen jullie de invoerbestanden vinden die ik gebruikt heb voor het simuleren van Tamara ten Den's dataset. Hebben jullie hier genoeg aan? Of zijn jullie ook in de code van de kalibratiemodule geïnteresseerd.

Groeten,

Herman


________________________________________
From: Wit, Allard de <allard.dewit@wur.nl>
Sent: Monday, December 7, 2026 10:10 AM
To: Kallenberg, Michiel <michiel.kallenberg@wur.nl>; Berghuijs, Herman <herman.berghuijs@wur.nl>
Cc: Bree, Ron van <ron.vanbree@wur.nl>
Subject: RE: Reproduceren calibratie op de ten Den set (Field Crop Research)

Hoi Michiel,
 
Ik weet dat Herman inderdaad de parameterisatie van de bodem heeft aangepast omdat er veel meer N beschikbaar kwam uit de bodem dan met de standaard parameterisatie. Waarschijnlijk als gevolg van organische bemesting van het perceel in voorgaande seizoenen.
 
Nu zullen er kleine verschillen optreden omdat de paper met PCSE 6.0 gedaan is en je gebruikt in het notebook PCSE 6.1 waar die bug in de WOFOST 8.1 assimilatie is opgelost.
 
@Berghuijs, Herman: heb jij die calibratie procedure nog ergens op jouw laptop staan?
 
Groeten,
 
Allard
 
 
 
 
From: Kallenberg, Michiel <michiel.kallenberg@wur.nl>
Sent: Friday, December 4, 2026 11:15
To: Berghuijs, Herman <herman.berghuijs@wur.nl>; Wit, Allard de <allard.dewit@wur.nl>
Cc: Bree, Ron van <ron.vanbree@wur.nl>
Subject: Reproduceren calibratie op de ten Den set (Field Crop Research)
 
Hoi Herman en Allard,
 
Voor een paper over differentiable modeling met diffWOFOST willen we graag een case studie includeren. We hadden daarvoor de studie van Tamara in gedachten. Ik begreep dat jullie daar dit jaar over hebben gepubliceerd (https://www.sciencedirect.com/science/article/pii/S0378429026000729). Ik wilde graag de calibratie die daar wordt gebruikt overnemen. Met (flinke) hulp van wat AI tools ben ik een eind gekomen, maar voor Vredepeel lukt het niet helemaal. Een groot deel van de gesimuleerde variabelen matcht heel aardig, alleen de mineralisatie verschilt nogal. Mogelijk ligt dat aan een andere parametrisatie van de bodem. 
 
Graag zou ik willen vragen of jullie de calibratie ergens hebben staan (in een github ofzo) dan kan ik het verder proberen te reproduceren. 
 
Zelf heb ik er ook het een en ander over opgeschreven (met flinke hulp van AI):
Hier een pdf die wat uitleg geeft over wat ik heb gedaan en vergelijkingen maakt met de simulaties uit de paper: https://github.com/WUR-AI/diffWOFOST/blob/23cb509bef0b707f6ba3a5c5faea7525406eb560/docs/notebooks/berghuijs_potato_reproduction.pdf. Zoals gezegd: voor veel model-outputs matcht de curve heel goed, maar voor mineralisatie een stuk minder. Wellicht zien jullie kans er naar te kijken. 
 
Ik heb ook nog een notebook gemaakt om het te runnen; dat meer als naslagwerk: (https://colab.research.google.com/github/WUR-AI/diffWOFOST/blob/70ba80d84f6f082e133e9e7209c417272137ff9a/docs/notebooks/reproduce_berghuijs_potato.ipynb).
 
Overigens is het idee voor dat paper vrij simpel: bijvoorbeeld kijken of we de NSLLV-lookup table kunnen vervangen met een neural net. 
 
groeten,
Michiel
 
Michiel Kallenberg l Researcher
E: michiel.kallenberg@wur.nl
Artificial Intelligence
Wageningen University & Research
PO Box 16 | 6700 AA | Wageningen
Wageningen Campus l Building 107 (Radix)

 