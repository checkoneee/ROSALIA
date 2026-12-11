"""Candidate anatomical labels (CXAS-style) offered to the LLM per coarse category."""

thoracic_spine = [
    "thoracic spine",
    "vertebrae T1",
    "vertebrae T2",
    "vertebrae T3",
    "vertebrae T4",
    "vertebrae T5",
    "vertebrae T6",
    "vertebrae T7",
    "vertebrae T8",
    "vertebrae T9",
    "vertebrae T10",
    "vertebrae T11",
    "vertebrae T12",
]

all_vertebrae = [
    "vertebrae L1",
    "vertebrae L2",
    "vertebrae L3",
    "vertebrae L4",
    "vertebrae L5",
    "vertebrae T1",
    "vertebrae T2",
    "vertebrae T3",
    "vertebrae T4",
    "vertebrae T5",
    "vertebrae T6",
    "vertebrae T7",
    "vertebrae T8",
    "vertebrae T9",
    "vertebrae T10",
    "vertebrae T11",
    "vertebrae T12",
    "vertebrae C1",
    "vertebrae C2",
    "vertebrae C3",
    "vertebrae C4",
    "vertebrae C5",
    "vertebrae C6",
]

cervical_spine = [
    "vertebrae C1",
    "vertebrae C2",
    "vertebrae C3",
    "vertebrae C4",
    "vertebrae C5",
    "vertebrae C6",
]

lumbar_spine = [
    "lumbar spine",
    "vertebrae L1",
    "vertebrae L2",
    "vertebrae L3",
    "vertebrae L4",
    "vertebrae L5",
]

clavicle_set = ["clavicles", "clavicle left", "clavicle right"]

scapula_set = [
    "scapulas",
    "scapula left",
    "scapula right",
]

humerus = [
    "humerus",
    "humerus left",
    "humerus right",
]

rib = [
    "rib_cartilage"
    "posterior 12th rib right",
    "posterior 12th rib left",
    "anterior 11th rib right",
    "posterior 11th rib right",
    "anterior 11th rib left",
    "posterior 11th rib left",
    "anterior 10th rib right",
    "posterior 10th rib right",
    "anterior 10th rib left",
    "posterior 10th rib left",
    "anterior 9th rib right",
    "posterior 9th rib right",
    "anterior 9th rib left",
    "posterior 9th rib left",
    "anterior 8th rib right",
    "posterior 8th rib right",
    "anterior 8th rib left",
    "posterior 8th rib left",
    "anterior 7th rib right",
    "posterior 7th rib right",
    "anterior 7th rib left",
    "posterior 7th rib left",
    "anterior 6th rib right",
    "posterior 6th rib right",
    "anterior 6th rib left",
    "posterior 6th rib left",
    "anterior 5th rib right",
    "posterior 5th rib right",
    "anterior 5th rib left",
    "posterior 5th rib left",
    "anterior 4th rib right",
    "posterior 4th rib right",
    "anterior 4th rib left",
    "posterior 4th rib left",
    "anterior 3rd rib right",
    "posterior 3rd rib right",
    "anterior 3rd rib left",
    "posterior 3rd rib left",
    "anterior 2nd rib right",
    "posterior 2nd rib right",
    "anterior 2nd rib left",
    "posterior 2nd rib left",
    "anterior 1st rib right",
    "posterior 1st rib right",
    "anterior 1st rib left",
    "posterior 1st rib left",
]

ribsuper = [
    "12th rib",
    "12th rib",
    "anterior 11th rib",
    "posterior 11th rib",
    "anterior 10th rib",
    "posterior 10th rib",
    "anterior 9th rib",
    "posterior 9th rib",
    "anterior 8th rib",
    "posterior 8th rib",
    "anterior 7th rib",
    "posterior 7th rib",
    "anterior 6th rib",
    "posterior 6th rib",
    "anterior 5th rib",
    "posterior 5th rib",
    "anterior 4th rib",
    "posterior 4th rib",
    "anterior 3rd rib",
    "posterior 3rd rib",
    "anterior 2nd rib",
    "posterior 2nd rib",
    "anterior 1st rib",
    "posterior 1st rib",
]

sternum = [
    "sternum",
]

diaphragm = [
    "diaphragm",
    "left hemidiaphragm",
    "right hemidiaphragm",
]

mediastinum = [
    "esophagus",
    "cardiomediastinum",
    "upper mediastinum",
    "lower mediastinum",
    #"anterior mediastinum",
    #"middle mediastinum",
    #"posterior mediastinum",
]

mediastinum_others = [
    "paramediastinal",
    "right paramediastinal",
    "left paramediastinal",
]

abdomen = [
    "stomach",
    "small bowel",
    "duodenum",
    # "gallbladder",
    "liver",
    "pancreas",
    "kidney left",
    "kidney right",
]

heart = [
    "heart",
    "left cardiac", # 변형 --> prompt 고치기
    "right cardiac", # 변형
    "retrocardiac", # 추가
    "left retrocardiac", # 추가 
    "right retrocardiac", # 추가
    #"heart atrium left",
    #"heart atrium right",
    "heart myocardium",
    #"heart ventricle left",
    #"heart ventricle right",
    "cardiomediastinum", # 추가
]

heart_others = [
    "left cardiophrenic angle",
    "right cardiophrenic angle",
    "cardiophrenic angle",
    "mitral annulus",
]

breast = [
    # "breast",
    "breast left",
    "breast right",
]

trachea = [
    "trachea",
    "cervical trachea",
    "thoracic trachea",
    "distal trachea",
    "tracheal bifurcation",
    "airway",
]

zones = [
    "right upper zone lung",
    "right mid zone lung",
    "right lung base",
    "right apical zone lung",
    "left upper zone lung",
    "left mid zone lung",
    "left lung base",
    "left apical zone lung",
]

lobes = [
    "lung lower lobe left",
    "lung upper lobe left",
    "lung lower lobe right",
    "lung middle lobe right",
    "lung upper lobe right",
]

lung_halves = [
    "right lung",
    "left lung",
]

lung_others = [
    "right costophrenic angle",
    "left costophrenic angle",
    "costophrenic angle",
    "lingular",
    "right hilar",
    "left hilar",
    "hilar",
    "pulmonary",
    "bronchial"
]

pleura = [
    "right pleural",
    "left pleural",
    "pleural",
]

vessels = [
    "heart",
    "ascending aorta",
    "descending aorta",
    "thoracic aorta", # 추가
    "aortic arch",
    "pulmonary vasculature",
    #"pulmonary vessel" 
    "pulmonary artery",
    "pulmonary vein",
    "inferior vena cava",
]

lateral_view_location = [
    "lateral view location",
]

label_mapper = {
    "thoracic spine": [i for i in thoracic_spine],
    "cervical spine": [i for i in cervical_spine],
    "lumbar spine": [i for i in lumbar_spine],
    "clavicle": [i for i in clavicle_set],
    "scapula": [i for i in scapula_set],
    "rib": [i for i in rib],
    "sternum": [i for i in sternum],
    "diaphragm": [i for i in diaphragm],
    "mediastinum": [i for i in mediastinum+mediastinum_others],
    "abdomen": [i for i in abdomen],
    "heart": [i for i in heart + heart_others],
    "breast": [i for i in breast],
    "trachea": [i for i in trachea],
    "vessels": [i for i in vessels],
    "lung": [i for i in lung_halves + zones + lobes + lung_others],
    "pleura": [i for i in pleura],
    "lateral view location": [i for i in lateral_view_location],
}


