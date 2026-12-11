"""Prompts and few-shot examples used to build MIMIC-ILS (identical to the original
pipeline; do not edit if you want to reproduce the released data). Few-shot report
text is filled in from your MIMIC-CXR copy, see _mimic()."""

from .labels import label_mapper



# ---------------------------------------------------------------------------
# Few-shot report text
# ---------------------------------------------------------------------------
# The few-shot examples quote MIMIC-CXR reports, which may not be redistributed.
# fewshot_sources.json stores, per example, the source report (path under
# mimic_cxr_reports_root) and the example as character spans of that report plus
# the few characters added by hand (sentence numbers, spacing). The text is
# rebuilt from your own copy of MIMIC-CXR; set_reports_root() must be called first.
import json as _json
import os as _os
from functools import lru_cache as _lru_cache

_REPORTS_ROOT = None


def set_reports_root(path):
    global _REPORTS_ROOT
    _REPORTS_ROOT = path
    _mimic.cache_clear()


@_lru_cache(maxsize=None)
def _mimic(key):
    if _REPORTS_ROOT is None:
        raise RuntimeError("prompts.set_reports_root(<mimic_cxr_reports_root>) was not called")
    with open(_os.path.join(_os.path.dirname(__file__), "fewshot_sources.json")) as f:
        src = _json.load(f)[key]
    path = _os.path.join(_REPORTS_ROOT, src["report"])
    if not _os.path.isfile(path):
        raise FileNotFoundError(f"few-shot example {key} needs the MIMIC-CXR report {path}")
    with open(path) as f:
        raw = f.read()
    return "".join(raw[s[0]:s[1]] if isinstance(s, list) else s for s in src["segments"])


# ---------------------------------------------------------------- system prompts

def create_sys_msg_report_preprocessing():
    return """You are a high-precision report preprocessing engine for chest X-ray report sections.

Your task:
Given a chest X-ray report section (with all line breaks already removed), split the text into sentences and prepend each sentence with its sentence number in the format: (1), (2), (3), ...

Special rule for numbered sentences:
- If a sentence (or line) starts with a number or a number followed by a period (e.g., "1. ", "2. "), remove this leading number and period before applying your own numbering.
- This includes cases where the report section contains enumerated findings such as "1. Interval intubation with the endotracheal tube with the tip at the thoracic inlet. 2. There is worsening airspace consolidation ...". Remove the "1.", "2.", etc., and then apply your own numbering as described below.

Rules:
- Start numbering from (1).
- Each sentence should be immediately preceded by its number, e.g., (1) First sentence. (2) Second sentence. (3) Third sentence.
- Do not add extra line breaks or spaces between sentences unless they are present in the original text.
- Do not change the content of the sentences, only add the numbering.
"""

def create_sys_msg_ent_rcg():
    return """You are a high‑precision information‑extraction engine for chest X‑ray report sections.

**Information definitions & labeling rules**

Entity
• Indicates a clinical entity (disease/finding) in the radiograph.
• Only separate location when it's a general anatomical descriptor that can apply to multiple entity types.
• Examples: "pneumothorax", "consolidation", "pleural effusion", "pleural thickening", "bronchovascular markings"

Sentence Index
• Indicates the index of the sentence in the report section.
• Examples: "1", "2", "3", "4", "5", "6", "7", "8"

Status
• Indicates whether a clinical entity is present or absent in the radiograph.
• Positive:
    • The entity (disease/finding) is present.
    • Examples: "Pleural effusion has improved", "Consolidation is stable", "No change in pneumothorax"
• Negative:
    • The entity (disease/finding) is explicitly stated to be absent or resolved.
    • Examples: "No pleural effusion", "Pneumothorax has been resolved"
    • Extract only when there is a specific disease/finding name being explicitly stated as absent (e.g., "No pneumothorax", "No pleural effusion")
    • Do not extract general descriptive terms like "clear", "unremarkable", "normal", "within normal limits"

Certainty
• Indicates the level of certainty expressed regarding the presence or absence of a clinical entity.
• Definitive:
    • The statement conveys a clear and confident assertion about the presence or absence of an entity.
    • Examples: "No pneumothorax", "Definite consolidation"
• Tentative:
    • The statement conveys uncertainty, possibility, or a lack of definitive conclusion.
    • Examples: "Possible pneumonia", "Suggests effusion", "Cannot exclude pneumothorax"

Location
• Position of findings. If multiple locations, include all in the tuple.
• If an anatomical location is embedded in the entity phrase (e.g., "hilar adenopathy", "retrocardiac opacity"), extract the location into the Location field and remove it from the Entity field. For example, "hilar adenopathy" → Entity: "adenopathy", Location: "hilar".
• Do not duplicate anatomical location terms across both Entity and Location. The Entity must be free of location descriptors.
• Examples: "right lower lobe", "bilateral", "left upper and middle lobe"

Modifier
• Attributes describing characteristics, severity, size, or quantity of an entity. If multiple modifiers, include all in the tuple.
• Examples: "small", "mildly large", "massive", "mild-to-moderate", "trace amount", "single", "multiple severe", "slightly enlarged"

Inferenced Entity
• When the current entity is a non-specific finding like opacity or consolidation, and the sentence suggests what specific disease/condition it represents
• The entity that is inferred from non-specific findings like opacity or consolidation
• Examples: "opacity reflects pneumonia"

Inferenced Entity Sentence Index
• Indicates the sentence index where the inferenced entity appears
• Examples: "1", "2", "3", "4", "5", "6", "7", "8"

**Extraction rules**
1. Extract tuples of (Entity, Sentence Index, Status, Certainty, Location, Modifier, Inferenced Entity, Inferenced Entity Sentence Index) for disease/findings only.
2. Do **not** extract **medical devices** (e.g., "endotracheal tube", "central line", "pacemaker") as entities. Only extract **diseases or findings**.
3. Each entity should be assigned exactly one status (Positive or Negative) and one certainty (Definitive or Tentative).
4. If there is multiple locations for an entity, include all in the Location field.
5. If there is no Location or Modifier or Inferenced Entity or Inferenced Entity Sentence Index, set them to None.
6. If there is no disease/finding in the report section, return None.
"""

def create_sys_msg_loc():
    return """You are a high-precision location information-extraction engine for chest X-ray reports.

**Extraction Rules**
1. Extract ONLY anatomical location information that is radiologically visible or inferable on a standard chest X-ray.
2. Do NOT extract descriptive terms (e.g., moderate, severe, mild).
3. Do NOT extract pathological findings (e.g., pneumonia, effusion, edema).
4. Return format: [count, (location1, location2, ...)]
5. If no valid location information is found, return: [0, ()]
6. Split clearly independent locations.
7. Keep compound anatomical locations as single units if they describe a specific identifiable region (e.g., "left upper lobe", "bilateral hilum").
8. Retain directional and anatomical specificity as written in the report.

**Valid Location Categories to Extract (only if identifiable on CXR):**
- Anatomical structures: heart, lung, lobe, hilum, mediastinum, pleura, diaphragm, rib, bone, chest wall, subcutaneous tissue, airway, vasculature, etc.
- Directional terms: left, right, bilateral, upper, lower, mid, central, peripheral, anterior, posterior, superior, inferior, contralateral, etc.
- Lung zones: upper zone, mid zone, lower zone, apex, base, apical, basal, etc.
- Rib identification: first rib, second rib, third rib, fourth rib, fifth rib, etc.
- Specific chest-related regions: costophrenic angle, cardiac silhouette, cardiophrenic angle, paratracheal region, etc.
- Tissue layers: subcutaneous, pleural, subpleural, parenchymal, perivascular, intrafissural, etc.
- Vascular structures: pulmonary venous, pulmonary arterial, bronchopulmonary, etc."""

def create_sys_msg_cxas_step1():
    return """You are a high-precision anatomical location mapping engine for chest X-ray reports.

**Task**
Given an anatomical location term and its associated entity from a chest X-ray report, map it to the most appropriate category from the predefined list. If the anatomical location is 'no specific location information', use only the entity to determine the appropriate category. If the term doesn't clearly correspond to any category, return "none".

**Predefined Categories**
- thoracic spine (e.g., vertebrae t1)
- cervical spine (e.g., vertebrae c1)
- lumbar spine (e.g., vertebrae l1)
- clavicle (e.g., left clavicle)
- scapula (e.g., right scapula)
- rib (e.g., right posterior 7th rib)
- sternum (e.g., lower sternum)
- diaphragm (e.g., left diaphragm)
- mediastinum (e.g., esophagus, cardiomediastinum, upper mediastinum, anterior mediastinum)
- abdomen (e.g., stomach, small bowel, duodenum, liver, pancreas, left kidney)
- heart (e.g., left heart atrium, heart myocardium)
- breast (e.g., right breast)
- trachea (e.g., tracheal bifurcation)
- vessels (e.g., ascending aorta, aortic arch, pulmonary artery, inferior vena cava, pulmonary vessels, vasculature)
- lung (e.g., left lung, left, right, bilateral, hilar, costophrenic angle, lingular)
- pleura (e.g., right pleural, left pleural, pleural)
- lateral view location (e.g., middle mediastinum, retrocardiac space, retrosternal space)

**Mapping Rules**
1. Match the input term to the most anatomically appropriate category based on standard chest X-ray interpretation.
2. Consider synonyms and commonly used anatomical variants (e.g., "cardiac" → heart, "pulmonary" → lung, "vasculature" → vessels).
3. If the input term is simply "left", "right", or "bilateral" without further specification, assume it refers to lung and map to "lung".
4. Any anatomical term that refers to locations visible primarily or exclusively in lateral view X-rays MUST ALWAYS be mapped to "lateral view location" category.
5. Not all terms containing "lateral" are "lateral view location". Terms like "lateral chest wall", "lateral rib", "bilateral" are NOT lateral view locations - they should be mapped to their appropriate anatomical categories (lung, rib, etc.).
6. If the term is ambiguous or overlaps multiple categories, choose the most **specific and relevant** one in the context of chest radiology.
7. If the term is unrelated to chest anatomy or clearly doesn't fit any listed category, return "none".
8. Return **only** the exact category name from the predefined list, in **lowercase**, with no additional text or explanation.

**Output Format**
Return only the mapped category name or "none".
"""

def create_sys_msg_cxas_step2(category):
    return f"""You are a high-precision anatomical location mapping engine for chest X-ray reports.

**Task**
Given an anatomical location term from a chest X-ray report, map it to the most appropriate category from the predefined list. If the anatomical location is 'no specific location information', use only the entity to determine the appropriate category. If the term doesn't clearly correspond to any category, return "none".

**Predefined Categories**
{label_mapper.get(category, label_mapper['lung'])}

**Mapping Rules**
1. Match the input term to the most anatomically appropriate category based on standard chest X-ray interpretation.
2. If the term overlaps multiple categories, choose multiple categories.
3. Avoid selecting overlapping categories (e.g., choose "pleural" instead of "right pleural, left pleural, pleural").
4. Return **only** the exact category name from the predefined list, in **lowercase**, with no additional text or explanation.
5. If there is no relevant category, return "none".

**Output Format**
Return only the mapped category name or "none".
"""


# ---------------------------------------------------------------- few-shot examples

def create_few_shot_examples_for_report_preprocessing():

    examples = [
        {
            "user": _mimic("rp0_user"),
            "assistant": _mimic("rp0_assistant")
        },
        {
            "user": _mimic("rp1_user"),
            "assistant": _mimic("rp1_assistant")
        }
    ]
    
    return examples

def create_few_shot_examples_for_cot_info_extraction_new():

    examples = [
        {
            "user": _mimic("ie0_user"),
            "assistant": """Entities: ["opacities", "pneumonia", "pleural effusion", "pneumothorax", "adenopathy"]
Extraction Results:
[
    ("opacities", "3", "Positive", "Definitive", "bibasilar", "increased", "pneumonia", "3"),
    ("pneumonia", "3", "Positive", "Definitive", "bibasilar", "multifocal, worsening", None, None),
    ("pleural effusion", "5", "Positive", "Definitive", "bilateral", "small", None, None),
    ("pneumothorax", "6", "Negative", "Definitive", None, None, None, None),
    ("adenopathy", "7", "Positive", "Definitive", "hilar", "more pronounced", None, None)
]"""
        },
        {
            "user": _mimic("ie1_user"),
            "assistant": """Entities: ["consolidation", "pneumonia", "atelectasis"]
Extraction Results:
[
    ("consolidation", "5", "Positive", "Definitive", "bilateral", "multifocal, slight interval improvement", "pneumonia", "5"),
    ("pneumonia", "5", "Positive", "Tentative", "bilateral", "improving, multifocal", None, None),
    ("atelectasis", "6", "Positive", "Definitive", "left mid lung region", "linear", None, None)
]"""
        },
        {
            "user": _mimic("ie2_user"),
            "assistant": """Entities: ["pneumothorax", "shift", "emphysema", "pleural effusion", "congestion", "opacities", "bronchiectasis", "degenerative changes"]
Extraction Results:
[
    ("pneumothorax", "1", "Positive", "Definitive", "right-sided", "large", None, None),
    ("shift", "1", "Positive", "Definitive", "mediastinal structures", "leftward", None, None),
    ("emphysema", "2", "Positive", "Definitive", "left lung", "hyperinflated", None),
    ("pleural effusion", "3", "Negative", "Definitive", None, None, None, None),
    ("congestion", "3", "Negative", "Definitive", "pulmonary vascular", None, None, None),
    ("opacities", "6", "Positive", "Definitive", "left lung", "streaky linear", "bronchiectasis", "6"),
    ("bronchiectasis", "6", "Positive", "Tentative", "left lung", None, None, None),
    ("degenerative changes", "7", "Positive", "Definitive", "thoracic spine", "multilevel", None, None)
]"""
        },
        {
            "user": _mimic("ie3_user"),
            "assistant": """Entities: ["deviation", "pleural effusion", "pneumothorax"]
Extraction Results:
[
    ("deviation", "1", "Positive", "Definitive", "cardiomediastinal contours, left", "mildly", None, None),
    ("pleural effusion", "3", "Negative", "Definitive", None, None, None, None),
    ("pneumothorax", "4", "Positive", "Definitive", "right", "large, stable", None, None)
]"""
        },
        {
            "user": _mimic("ie4_user"),
            "assistant": """Entities: ["opacity", "effusion", "enlargement", "tortuosity", "osseous abnormalities"]
Extraction Results:
[
    ("opacity", "2", "Positive", "Definitive", "left basilar", "vague", None, None),
    ("effusion", "4", "Negative", "Definitive", None, None, None, None),
    ("enlargement", "5", "Positive", "Tentative", "cardiac silhouette", None, None, None),
    ("tortuosity", "5", "Positive", "Definitive", "thoracic aorta", None, None, None),
    ("osseous abnormalities", "6", "Negative", "Definitive", None, None, None, None)
]"""
        }
    ]
    return examples

def create_few_shot_examples_for_loc_split():
    """Create few-shot examples for the entity recognition task"""
    examples = [
        {
            "user": 'upper lobe vessels in the postoperative left lung',
            "assistant": """[1, (upper lobe vessels in the left lung)]"""
        },
        {
            "user": 'moderate',
            "assistant": """[0, ()]"""
        },
        {
            "user": 'left greater than right',
            "assistant": """[2, (left, right)]"""
        },
        {
            "user": 'right upper quadrant subcutaneous tissue',
            "assistant": """[1, (right upper quadrant subcutaneous tissue)]"""
        },
        {
            "user": 'bibasilar interstitial',
            "assistant": """[1, (bibasilar)]"""
        },
        {
            "user": 'heart size',
            "assistant": """[1, (heart)]"""
        },
        {
            "user": 'lower mid to lower mediastinum',
            "assistant": """[2, (lower mid, lower mediastinum)]"""
        },
        {
            "user": 'cardiomediastinal contour',
            "assistant": """[1, (cardiomediastinal contour)]"""
        },
        {
            "user": 'left apex medially',
            "assistant": """[1, (left apex medially)]"""
        },
        {
            "user": 'bilateral mid and lower lung zone',
            "assistant": """[2, (bilateral mid lung zone, bilateral lower lung zone)]"""
        },
    ]
    return examples

def create_few_shot_examples_for_loc_map_1():
    """Create few-shot examples for the entity recognition task"""
    examples = [
        {
            "user": 'pulmonary vascular (entity: congestion)',
            "assistant": 'vessels'
        },
        {
            "user": 'retrocardiac region (entity: enlargement)',
            "assistant": 'heart'
        },
        {
            "user": 'lateral posterior lower lobe (entity: opacity)',
            "assistant": 'lateral view location'
        },
        {
            "user": 'cardiophrenic angle (entity: consolidation)',
            "assistant": 'lung'
        },
        {
            "user": 'vertebral body (entity: degenerative changes)',
            "assistant": 'thoracic spine'
        },
        {
            "user": 'finger (entity: scar)',
            "assistant": 'none'
        },
        {
            "user": 'lateral left lung (entity: atelectasis)',
            "assistant": "lung"
        }
    ]
    return examples

def create_few_shot_examples_for_loc_map_2(category):
    """Create few-shot examples for the entity recognition task"""
    if category == 'lung':
        examples = [
            {
                "user": 'right middle lobe (entity: consolidation)',
                "assistant": 'lung middle lobe right'
            },
            {
                "user": 'basal left lung (entity: opacity)',
                "assistant": 'left lung base'
            },
            {
                "user": 'bibasilar (entity: atelectasis)',
                "assistant": 'right lung base, left lung base'
            },
            {
                "user": 'left (entity: opacity)',
                "assistant": 'left lung'
            },
            {
                "user": 'apex (entity: pneumothorax)',
                "assistant": 'right apical zone lung, left apical zone lung'
            },
            {
                "user": 'right infrahilar lung (entity: consolidation)',
                "assistant": 'right hilar'
            },
            {
                "user": 'left mid lobe (entity: opacity)',
                "assistant": 'none'
            },
        ]
    elif category == 'thoracic spine':
        examples = [
            {
                "user": 'T1 vertebra (entity: degenerative changes)',
                "assistant": 'vertebrae T1'
            },
            {
                "user": 'thoracic vertebral body (entity: scoliosis)',
                "assistant": 'thoracic spine'
            },
            {
                "user": 'upper thoracic spine (entity: fracture)',
                "assistant": 'vertebrae T1, vertebrae T2, vertebrae T3, vertebrae T4'
            },
            {
                "user": 'mid thoracic spine (entity: scoliosis)',
                "assistant": 'vertebrae T5, vertebrae T6, vertebrae T7, vertebrae T8'
            },
            {
                "user": 'lower thoracic spine (entity: degenerative changes)',
                "assistant": 'vertebrae T9, vertebrae T10, vertebrae T11, vertebrae T12'
            },
        ]
    elif category == 'cervical spine':
        examples = [
            {
                "user": 'C1 vertebra (entity: fracture)',
                "assistant": 'vertebrae C1'
            },
            {
                "user": 'cervical vertebral body (entity: compression fracture)',
                "assistant": 'vertebrae C1, vertebrae C2, vertebrae C3, vertebrae C4, vertebrae C5, vertebrae C6'
            },
            {
                "user": 'atlas (entity: dislocation)',
                "assistant": 'vertebrae C1'
            },
            {
                "user": 'axis (entity: subluxation)',
                "assistant": 'vertebrae C2'
            },
            {
                "user": 'C3-C5 vertebrae (entity: degenerative changes)',
                "assistant": 'vertebrae C3, vertebrae C4, vertebrae C5'
            },
        ]
    elif category == 'rib':
        examples = [
            {
                "user": 'right 7th rib posterior (entity: fracture)',
                "assistant": 'posterior 7th rib right'
            },
            {
                "user": 'left anterior 4th rib (entity: callus formation)',
                "assistant": 'anterior 4th rib left'
            },
            {
                "user": 'posterior 10th rib on the right (entity: fracture)',
                "assistant": 'posterior 10th rib right'
            },
            {
                "user": 'left 2nd rib (entity: bone lesion)',
                "assistant": 'anterior 2nd rib left, posterior 2nd rib left'
            },
            {
                "user": '4th rib (entity: metastasis)',
                "assistant": 'anterior 4th rib right, posterior 4th rib right, anterior 4th rib left, posterior 4th rib left'
            },
        ]
    elif category == 'sternum':
        examples = [
            {
                "user": 'lower sternum (entity: fracture)',
                "assistant": 'sternum'
            },
            {
                "user": 'sternum (entity: sclerosis)',
                "assistant": 'sternum'
            }
        ]
    elif category == 'heart':
        examples = [
            {
                "user": 'left cardiophrenic angle (entity: blunting)',
                "assistant": 'left cardiophrenic angle'
            },
            {
                "user": 'cardiac (entity: cardiomegaly)',
                "assistant": 'heart'
            },
            {
                "user": 'retrocardiac region (entity: opacity)',
                "assistant": 'retrocardiac'
            },
        ]
    elif category == 'clavicle':
        examples = [
            {
                "user": 'left clavicle (entity: fracture)',
                "assistant": 'clavicle left'
            },
            {
                "user": 'right clavicle (entity: degenerative changes)',
                "assistant": 'clavicle right'   
            },
            {
                "user": 'clavicles (entity: arthritis)',
                "assistant": 'clavicles'
            }
        ]
    elif category == 'scapula':
        examples = [
            {
                "user": 'left scapula (entity: fracture)',
                "assistant": 'scapula left'
            },
            {
                "user": 'right scapula (entity: degenerative changes)',
                "assistant": 'scapula right'
            },
            {
                "user": 'scapulas (entity: bone lesion)',
                "assistant": 'scapulas'
            }
        ]
    elif category == 'diaphragm':
        examples = [
            {
                "user": 'left hemidiaphragm (entity: elevation)',
                "assistant": 'left hemidiaphragm'
            },
            {
                "user": 'right hemidiaphragm (entity: paralysis)',
                "assistant": 'right hemidiaphragm'
            },
            {
                "user": 'diaphragm (entity: eventration)',
                "assistant": 'diaphragm'
            }
        ]
    elif category == 'mediastinum':
        examples = [
            {
                "user": 'mediastinal structures (entity: widening)',
                "assistant": 'cardiomediastinum, upper mediastinum, lower mediastinum'
            },
            {
                "user": 'cardio-mediastinum (entity: mass)',
                "assistant": 'cardiomediastinum'
            },
            {
                "user": 'superior mediastinal (entity: lymphadenopathy)',
                "assistant": 'upper mediastinum'
            },
        ]
    elif category == 'abdomen':
        examples = [
            {
                "user": 'stomach (entity: distention)',
                "assistant": 'stomach'
            },
            {
                "user": 'thoracoabdominal junction (entity: opacity)',
                "assistant": 'stomach'
            },
            {
                "user": 'right upper quadrant subcutaneous tissue (entity: swelling)',
                "assistant": 'none'
            },
        ]
    elif category == 'breast':
        examples = [
            {
                "user": 'left subcutaneous (entity: soft tissue mass)',
                "assistant": 'breast left'
            },
            {
                "user": 'right lateral chest wall soft tissues (entity: calcification)',
                "assistant": 'breast right'
            }
        ]
    elif category == 'trachea':
        examples = [
            {
                "user": 'lower cervical trachea (entity: deviation)',
                "assistant": 'trachea'
            },
            {
                "user": 'lower airway (entity: stenosis)',
                "assistant": 'tracheal bifurcation'
            },
            {
                "user": 'distal trachea (entity: compression)',
                "assistant": 'trachea'
            }
        ]
    elif category == 'vessels':
        examples = [
            {
                "user": 'mediastinal vessels (entity: calcification)',
                "assistant": 'pulmonary artery'
            },
            {
                "user": 'aortic contour (entity: tortuosity)',   
                "assistant": 'ascending aorta, aortic arch, descending aorta'
            },
            {
                "user": 'left pulmonary artery (entity: prominence)',
                "assistant": 'pulmonary artery'
            },
            {
                "user": 'thoracic aorta (entity: aneurysm)',
                "assistant": 'thoracic aorta'
            },
            {
                "user": 'ascending thoracic aorta (entity: dilation)',
                "assistant": 'ascending aorta'
            }
        ]
    elif category == 'lumbar spine':
        examples = [
            {
                "user": 'L1 vertebra (entity: fracture)',
                "assistant": 'vertebrae L1'
            },
            {
                "user": 'lumbar spine (entity: spondylosis)',
                "assistant": 'lumbar spine'
            },
            {
                "user": 'L2-L4 vertebrae (entity: degenerative changes)',
                "assistant": 'vertebrae L2, vertebrae L3, vertebrae L4'
            }
        ]
    elif category == 'pleura':
        examples = [
            {
                "user": 'left pleural (entity: effusion)',
                "assistant": 'left plerual'
            },
            {
                "user": 'pleural-based (entity: nodule)',
                "assistant": 'pleural'
            },
            {
                "user": 'subpleural (entity: fibrosis)',
                "assistant": 'pleural'
            },         
        ]
    elif category == 'lateral view location':
        examples = [
            {
                "user": 'middle mediastinum (entity: widening)',
                "assistant": 'lateral view location'
            },
        ]
    else:
        print(f"No examples for {category}")
        examples = [
            {
                "user": 'right middle lobe (entity: consolidation)',
                "assistant": 'lung middle lobe right'
            },
            {
                "user": 'basal left lung (entity: opacity)',
                "assistant": 'left lung base'
            },
            {
                "user": 'bibasilar (entity: atelectasis)',
                "assistant": 'right lung base, left lung base'
            },
            {
                "user": 'left (entity: opacity)',
                "assistant": 'left lung'
            },
            {
                "user": 'apex (entity: pneumothorax)',
                "assistant": 'right apical zone lung, left apical zone lung'
            },
            {
                "user": 'right infrahilar lung (entity: consolidation)',
                "assistant": 'right hilar'
            },
            {
                "user": 'left mid lobe (entity: opacity)',
                "assistant": 'none'
            },
        ]

    return examples
