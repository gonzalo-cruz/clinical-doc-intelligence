"""Spanish AEMPS/CIMA generic names for the generated US medication strings.

Synthea writes US English product labels such as ``Amoxicillin 250 MG /
Clavulanate 125 MG Oral Tablet``. Printing them verbatim in a Spanish note
leaks English pharmacy vocabulary and makes the note look unlike a Spanish
discharge summary (``docs/10-realism-gap.md``, V2-08). This module maps those
product strings to Spanish generic names in the AEMPS/CIMA style.

The table is a translation layer, not clinical advice: it maps the active
ingredient aliases Synthea uses (salts, brand suffixes and combination
products included) to the corresponding Spanish generic name. Matching is by
token, longest alias first, and a combination keeps the order of the source
product (``paracetamol / oxicodona``). An unrecognised string is returned
unchanged rather than guessed, so a record outside the lexicon still renders
and the gap study can measure the remaining English names honestly.

The labels are our own Spanish generic names, not a reproduction of a licensed
CIMA record. No patient data or real prescription enters this table.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Final

from cdi.extract import Language

# English ingredient/brand alias -> Spanish AEMPS/CIMA generic name. Keys are
# normalized token sequences (lower case, punctuation ignored). Longest-first
# matching means "penicillin v" wins over "penicillin".
SPANISH_MEDICATION_TERMS: Final[MappingProxyType[str, str]] = MappingProxyType(
    {
        "acetaminophen": "paracetamol",
        "adalimumab": "adalimumab",
        "ado-trastuzumab emtansine": "trastuzumab emtansina",
        "albuterol": "salbutamol",
        "alendronic acid": "ácido alendrónico",
        "alfentanil": "alfentanilo",
        "allopurinol": "alopurinol",
        "alteplase": "alteplasa",
        "amlodipine": "amlodipino",
        "amoxicillin": "amoxicilina",
        "ampicillin": "ampicilina",
        "anakinra": "anakinra",
        "anastrozole": "anastrozol",
        "aspirin": "ácido acetilsalicílico",
        "astemizole": "astemizol",
        "atazanavir": "atazanavir",
        "atenolol": "atenolol",
        "atomoxetine": "atomoxetina",
        "atorvastatin": "atorvastatina",
        "atovaquone": "atovacuona",
        "atropine sulfate": "atropina",
        "azathioprine": "azatioprina",
        "azithromycin": "azitromicina",
        "aztreonam": "aztreonam",
        "baricitinib": "baricitinib",
        "beclomethasone": "beclometasona",
        "benazepril": "benazepril",
        "benztropine": "benztropina",
        "bevacizumab": "bevacizumab",
        "bicalutamide": "bicalutamida",
        "bictegravir": "bictegravir",
        "bisoprolol": "bisoprolol",
        "bivalirudin": "bivalirudina",
        "botulinum toxin a": "toxina botulínica A",
        "brimonidine": "brimonidina",
        "budesonide": "budesonida",
        "buprenorphine": "buprenorfina",
        "buspirone": "buspirona",
        "calcipotriene": "calcipotriol",
        "canagliflozin": "canagliflozina",
        "carbamazepine": "carbamazepina",
        "carbidopa": "carbidopa",
        "carboplatin": "carboplatino",
        "carvedilol": "carvedilol",
        "cefaclor": "cefaclor",
        "cefazolin": "cefazolina",
        "cefdinir": "cefdinir",
        "cefotaxime": "cefotaxima",
        "cefpodoxime": "cefpodoxima",
        "ceftriaxone": "ceftriaxona",
        "cefuroxime": "cefuroxima",
        "cephalexin": "cefalexina",
        "cetirizine": "cetirizina",
        "chloroquine": "cloroquina",
        "chlorpheniramine": "clorfenamina",
        "ciprofloxacin": "ciprofloxacino",
        "cisplatin": "cisplatino",
        "clarithromycin": "claritromicina",
        "clavulanate": "ácido clavulánico",
        "clindamycin": "clindamicina",
        "clobetasol": "clobetasol",
        "clonazepam": "clonazepam",
        "clopidogrel": "clopidogrel",
        "cobicistat": "cobicistat",
        "codeine": "codeína",
        "colchicine": "colchicina",
        "cyclophosphamide": "ciclofosfamida",
        "cyclosporine": "ciclosporina",
        "dapsone": "dapsona",
        "darunavir": "darunavir",
        "denosumab": "denosumab",
        "desflurane": "desflurano",
        "dextromethorphan": "dextrometorfano",
        "diazepam": "diazepam",
        "didanosine": "didanosina",
        "digoxin": "digoxina",
        "dimethyl fumarate": "dimetil fumarato",
        "diphenhydramine": "difenhidramina",
        "docetaxel": "docetaxel",
        "dolutegravir": "dolutegravir",
        "donepezil": "donepezilo",
        "dornase alfa": "dornasa alfa",
        "dorzolamide": "dorzolamida",
        "doxorubicin": "doxorubicina",
        "doxylamine": "doxilamina",
        "doxycycline": "doxiciclina",
        "duloxetine": "duloxetina",
        "efavirenz": "efavirenz",
        "elvitegravir": "elvitegravir",
        "emtricitabine": "emtricitabina",
        "enalapril": "enalapril",
        "enoxaparin": "enoxaparina",
        "entecavir": "entecavir",
        "epinephrine": "adrenalina",
        "epirubicin": "epirubicina",
        "epoetin alfa": "epoetina alfa",
        "eptifibatide": "eptifibatida",
        "escitalopram": "escitalopram",
        "ethinyl estradiol": "etinilestradiol",
        "etonogestrel": "etonogestrel",
        "etoposide": "etopósido",
        "exemestane": "exemestano",
        "ezetimibe": "ezetimiba",
        "famotidine": "famotidina",
        "fentanyl": "fentanilo",
        "ferrous sulfate": "sulfato ferroso",
        "fexofenadine": "fexofenadina",
        "fluorouracil": "fluorouracilo",
        "fluoxetine": "fluoxetina",
        "fluticasone": "fluticasona",
        "fosamprenavir": "fosamprenavir",
        "fosfomycin": "fosfomicina",
        "fulvestrant": "fulvestrant",
        "furosemide": "furosemida",
        "galantamine": "galantamina",
        "glatiramer acetate": "acetato de glatirámero",
        "glycopyrrolate": "glicopirrolato",
        "heparin": "heparina",
        "hydralazine": "hidralazina",
        "hydrochlorothiazide": "hidroclorotiazida",
        "hydrocodone": "hidrocodona",
        "hydrocortisone": "hidrocortisona",
        "hydroxychloroquine": "hidroxicloroquina",
        "ibuprofen": "ibuprofeno",
        "indinavir": "indinavir",
        "insulin isophane": "insulina isofánica",
        "insulin lispro": "insulina lispro",
        "insulin regular": "insulina regular",
        "irbesartan": "irbesartán",
        "isoflurane": "isofluorano",
        "isosorbide dinitrate": "dinitrato de isosorbida",
        "ivabradine": "ivabradina",
        "ivacaftor": "ivacaftor",
        "labetalol": "labetalol",
        "lactulose": "lactulosa",
        "lamivudine": "lamivudina",
        "lamotrigine": "lamotrigina",
        "lapatinib": "lapatinib",
        "latanoprost": "latanoprost",
        "ledipasvir": "ledipasvir",
        "letrozole": "letrozol",
        "leucovorin": "folinato cálcico",
        "leuprolide": "leuprorelina",
        "levalbuterol": "levalbuterol",
        "levofloxacin": "levofloxacino",
        "levonorgestrel": "levonorgestrel",
        "leronlimab": "leronlimab",
        "levothyroxine": "levotiroxina",
        "lisinopril": "lisinopril",
        "lithium carbonate": "carbonato de litio",
        "lopinavir": "lopinavir",
        "loratadine": "loratadina",
        "lorazepam": "lorazepam",
        "losartan": "losartán",
        "lovastatin": "lovastatina",
        "medroxyprogesterone": "medroxiprogesterona",
        "memantine": "memantina",
        "meperidine": "petidina",
        "mesalamine": "mesalazina",
        "mestranol": "mestranol",
        "metformin": "metformina",
        "methadone": "metadona",
        "methotrexate": "metotrexato",
        "methylphenidate": "metilfenidato",
        "methylprednisolone": "metilprednisolona",
        "metoprolol": "metoprolol",
        "midazolam": "midazolam",
        "milnacipran": "milnaciprán",
        "mometasone": "mometasona",
        "morphine": "morfina",
        "naloxone": "naloxona",
        "naltrexone": "naltrexona",
        "naproxen": "naproxeno",
        "nebivolol": "nebivolol",
        "nelfinavir": "nelfinavir",
        "neratinib": "neratinib",
        "nicotine": "nicotina",
        "nitrofurantoin": "nitrofurantoína",
        "nitroglycerin": "nitroglicerina",
        "norelgestromin": "norelgestromina",
        "norepinephrine": "norepinefrina",
        "norethindrone": "noretisterona",
        "norethynodrel": "noretinodrel",
        "omeprazole": "omeprazol",
        "ondansetron": "ondansetrón",
        "oxaliplatin": "oxaliplatino",
        "oxycodone": "oxicodona",
        "paclitaxel": "paclitaxel",
        "palbociclib": "palbociclib",
        "pamidronate": "pamidronato",
        "pancreatin": "pancreatina",
        "penicillin g": "bencilpenicilina",
        "penicillin v": "fenoximetilpenicilina",
        "piperacillin": "piperacilina",
        "pitavastatin": "pitavastatina",
        "pramipexole": "pramipexol",
        "prasugrel": "prasugrel",
        "pravastatin": "pravastatina",
        "prednisone": "prednisona",
        "pregabalin": "pregabalina",
        "proparacaine": "proparacaína",
        "propofol": "propofol",
        "propranolol": "propranolol",
        "protamine": "protamina",
        "pyrimethamine": "pirimetamina",
        "quetiapine": "quetiapina",
        "quinapril": "quinapril",
        "raltegravir": "raltegravir",
        "ramipril": "ramipril",
        "remdesivir": "remdesivir",
        "remifentanil": "remifentanilo",
        "reteplase": "reteplasa",
        "ribociclib": "ribociclib",
        "rilpivirine": "rilpivirina",
        "rimabotulinumtoxinb": "toxina botulínica B",
        "ritonavir": "ritonavir",
        "rocuronium": "rocuronio",
        "rosuvastatin": "rosuvastatina",
        "sacubitril": "sacubitrilo",
        "salmeterol": "salmeterol",
        "saquinavir": "saquinavir",
        "scopolamine": "escopolamina",
        "sertraline": "sertralina",
        "sevoflurane": "sevoflurano",
        "simvastatin": "simvastatina",
        "sirolimus": "sirolimús",
        "sodium chloride": "cloruro de sodio",
        "sodium fluoride": "fluoruro de sodio",
        "sofosbuvir": "sofosbuvir",
        "spironolactone": "espironolactona",
        "stavudine": "estavudina",
        "sufentanil": "sufentanilo",
        "sulfamethoxazole": "sulfametoxazol",
        "sumatriptan": "sumatriptán",
        "tacrine": "tacrina",
        "tacrolimus": "tacrolimús",
        "tamoxifen": "tamoxifeno",
        "tazobactam": "tazobactam",
        "tocilizumab": "tocilizumab",
        "telmisartan": "telmisartán",
        "tenecteplase": "tenecteplasa",
        "tenofovir alafenamide": "tenofovir alafenamida",
        "tenofovir disoproxil": "tenofovir disoproxilo",
        "terfenadine": "terfenadina",
        "ticagrelor": "ticagrelor",
        "timolol": "timolol",
        "tirofiban": "tirofibán",
        "topiramate": "topiramato",
        "tramadol": "tramadol",
        "tranexamic acid": "ácido tranexámico",
        "trastuzumab": "trastuzumab",
        "trihexyphenidyl": "trihexifenidilo",
        "trimethoprim": "trimetoprima",
        "tropicamide": "tropicamida",
        "valsartan": "valsartán",
        "vancomycin": "vancomicina",
        "vasopressin": "vasopresina",
        "verapamil": "verapamilo",
        "vitamin b12": "cianocobalamina",
        "warfarin": "warfarina",
        "zalcitabine": "zalcitabina",
        "zidovudine": "zidovudina",
        "zoledronic acid": "ácido zoledrónico",
        # Product names that do not state an ingredient Synthea can match.
        "camila": "noretisterona",
        "errin": "noretisterona",
        "estrostep": "noretisterona / etinilestradiol",
        "jolivette": "noretisterona",
        "kalydeco": "ivacaftor",
        "kyleena": "levonorgestrel",
        "levora": "levonorgestrel / etinilestradiol",
        "liletta": "levonorgestrel",
        "mirena": "levonorgestrel",
        "natazia": "dienogest / valerato de estradiol",
        "norinyl": "noretisterona / mestranol",
        "nuvaring": "etonogestrel / etinilestradiol",
        "ortho tri cyclen": "norgestimato / etinilestradiol",
        "seasonique": "levonorgestrel / etinilestradiol",
        "trinessa": "norgestimato / etinilestradiol",
        "verzenio": "abemaciclib",
        "yaz": "drospirenona / etinilestradiol",
    }
)

_TOKEN = re.compile(r"[a-z0-9]+")

# Tokenized aliases, longest token sequence first so a specific ingredient
# beats a shorter prefix.
_ALIAS_TOKENS: tuple[tuple[tuple[str, ...], str], ...] = tuple(
    sorted(
        (
            (tuple(_TOKEN.findall(alias)), spanish)
            for alias, spanish in SPANISH_MEDICATION_TERMS.items()
        ),
        key=lambda item: (-len(item[0]), -sum(len(token) for token in item[0])),
    )
)


def _normalise_tokens(value: str) -> list[str]:
    """Return the matchable token sequence of a medication string."""
    return _TOKEN.findall(value.casefold())


def _ingredients(value: str) -> str | None:
    """Translate the known ingredients of one English product string."""
    tokens = _normalise_tokens(value)
    translations: list[str] = []
    consumed = [False] * len(tokens)
    position = 0
    while position < len(tokens):
        if consumed[position]:
            position += 1
            continue
        matched: tuple[tuple[str, ...], str] | None = None
        for alias_tokens, spanish in _ALIAS_TOKENS:
            end = position + len(alias_tokens)
            if end > len(tokens):
                continue
            if tuple(tokens[position:end]) != alias_tokens:
                continue
            matched = (alias_tokens, spanish)
            break
        if matched is None:
            position += 1
            continue
        alias_tokens, spanish = matched
        for index in range(position, position + len(alias_tokens)):
            consumed[index] = True
        if spanish not in translations:
            translations.append(spanish)
        position += len(alias_tokens)
    return " / ".join(translations) if translations else None


def medication_display(name: str, language: Language) -> str:
    """Return the medication name a note prints.

    Spanish maps a Synthea US product string to its Spanish AEMPS/CIMA generic
    name; English keeps the source string unchanged. A string already outside
    the table is kept as stated instead of raising, because a rare product in
    a held-out record must still render and be measured.

    Args:
        name: Medication name as the source record states it.
        language: Language of the note being rendered.

    Returns:
        The Spanish generic name, or the source string when no mapping exists
        or the note is English.
    """
    if language is Language.EN:
        return name
    translated = _ingredients(name)
    return translated if translated is not None else name


__all__ = ["SPANISH_MEDICATION_TERMS", "medication_display"]
