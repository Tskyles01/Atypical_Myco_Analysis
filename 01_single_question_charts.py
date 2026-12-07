#!/usr/bin/env python3
"""Summarize the 2026-12-06 1834 pediatric NTM REDCap RAW (coded) CSV export.

Install: python -m pip install pandas

Run:      python ntm_redcap_summary.py
Override: python ntm_redcap_summary.py "C:\\path\\to\\IncidenceGeographicD_DATA_2026-12-06_1834.csv" --out-dir "C:\\path\\to\\results"

Reads the CSV without modifying it. Results are descriptive, not treatment-effect
estimates. No cohort exclusion or value imputation is applied.

Compared with the earlier labeled-XLSX version:
  * Columns are matched by REDCap field name, not by position.
  * Coded values (0/1, 9, F/M, etc.) are decoded to the same labels the XLSX used,
    so all branching logic and level lists behave the same.
  * 28 free-text fields are now present (culture/PCR results, regimens, rationales, etc.).
    They are summarized as type "text" and their values are listed in text_field_values.csv.
    city, zipcode and im_radread are counted but their values are never listed.
"""

import argparse
import csv
from datetime import date
from pathlib import Path

import pandas as pd

DEFAULT_DIR = Path('/Users/tyskyles/Mayo/Research/Weidermann Lab/Atypical Myco Code')
PATTERN = 'IncidenceGeographicD_DATA_2*.csv'   # raw export; does not match the ..._DATA_LABELS_... files

KEYS = ('record_id', 'redcap_repeat_instrument', 'redcap_repeat_instance', 'redcap_data_access_group')

# Instrument name -> (REDCap repeat-instrument name in the CSV, unit of analysis)
GROUPS = {
    'demographics': ('', 'patient'), 'inclusion_criteria': ('', 'patient'),
    'medical_history_upon_original_presentation_to_any': ('', 'patient'),
    'physical_exam': ('physical_exam', 'exam instance'),
    'lab_work_at_any_time': ('', 'patient'), 'serology_workup': ('', 'patient'),
    'imaging': ('imaging', 'imaging instance'),
    'noted_genetic_polymorphisms': ('', 'patient'),
    'consultations_to_other_specialties': ('', 'patient'),
    'interventionsmanagement': ('interventionsmanagement', 'intervention instance'),
    'at_date_of_last_followup': ('', 'patient'),
}
DEMO, INC, HX, PE, LAB, SERO, IMG, GEN, CONS, TX, FU = GROUPS
FIELDS = {}   # field -> (instrument, kind, CSV column name or None)


def add(group, kind, names):
    for key in names.split():
        if key in FIELDS:
            raise ValueError(f'Duplicate schema field: {key}')
        FIELDS[key] = (group, kind, None if kind == 'descriptive' else key)


def cb(group, field, codes):
    FIELDS[field] = (group, 'checkbox', None)
    add(group, 'option', ' '.join(f'{field}___{code}' for code in codes.split()))


def text(group, names): add(group, 'text', names)


def status(group): add(group, 'category', group + '_complete')


add(DEMO, 'id', 'record_id')
add(DEMO, 'date', 'birth_dt')
add(DEMO, 'category', 'sex country state')
cb(DEMO, 'race', 'a b bm bb ba bc c n ng nh ns no p pc pb pf pi pj ph pk pl pp pt pv po m u x z o')
text(DEMO, 'oth_race country_oth city zipcode')
status(DEMO)
cb(INC, 'inclusion_criteria', '1 2 3 4 10')
status(INC)
add(HX, 'date', 'physpresent_dt idpresent_dt')
add(HX, 'category', 'phys idpresent asa')
add(HX, 'number', 'age priorsymp')
cb(HX, 'symptoms', '0 1 2 3 4 5 6')
cb(HX, 'comorb', '1 2 3 4 5 6 7 10')
text(HX, 'oth_phys comorb_aa comorb_oth')
status(HX)
add(PE, 'date', 'pe_dt')
add(PE, 'category', 'pe_phys pain comp_prev')
cb(PE, 'lymph', '1a 1b 2a 2b 3 4 5 6 7 8')
cb(PE, 'lymph_appear', '1 2 3 4 5 6 7 8')
text(PE, 'pe_oth_phys lymph_other')
add(PE, 'descriptive', 'necknodediag')
status(PE)
add(LAB, 'date', 'cbc_dt crp_dt quant_dt ppd_dt')
add(LAB, 'number', 'wbc neutr_tc neutr_pc lymph_tc lymph_pc mono_tc mono_pc eosin_tc eosin_pc baso_tc baso_pc')
add(LAB, 'category', 'crp_elevate quant_gold ppd')
status(LAB)
cb(SERO, 'infec_lab_oth', '1 2 3 4 5 6 7 8 9 10')
cb(SERO, 'neoplastic', '1 2 10')
text(SERO, 'neoplastic_oth')
status(SERO)
add(IMG, 'category', 'im_type im_cxr_nod')
add(IMG, 'date', 'im_dt')
cb(IMG, 'im_us', '1 2 3 4 5 6 7')
add(IMG, 'number', 'lesion_dim1 lesion_dim2')
cb(IMG, 'im_ct', '1 2 3 4 5 6 7')
text(IMG, 'im_radread')
add(IMG, 'descriptive', 'other_img_msg')
status(IMG)
add(GEN, 'category', 'genpoly genpoly_abnorm')
text(GEN, 'genpoly_abnorm_spec')
status(GEN)
cb(CONS, 'other_specialties', '1 2 3 4 5 6')
status(CONS)
add(TX, 'category', 'int_type int_abx_complete preop_ab postop_ab exc_skin int_inexc_type int_inexc_type_specialty '
    'int_comexc_fnm int_comexc_dfg int_comexc_stp int_comexc_subglremove biop_culture biop_mbculture biop_pcr txfail txfail_done')
cb(TX, 'contraind', '1 2 3 10')
add(TX, 'number', 'int_clinobs_length int_abx_length')
add(TX, 'date', 'int_dt')
cb(TX, 'biop_loc', '1 2 3 4 5 6 7 8 9 10 11 12 99')
PATH_SITES = 'lvl1a lvl1b lvl2a lvl2b lvl3 lvl4 lvl5a lvl5b lvl6 pot pph smg oth'.split()
for site in PATH_SITES:
    cb(TX, 'biop_pathread_' + site, '1 2 3 4 5 6 7 ' + ('8' if site == 'oth' else '9'))
cb(TX, 'txfail_spec', '1 2 3 4 5 99')
text(TX, 'contraind_oth int_clinobs_rat int_rat int_abx_regimen int_abx_stop preop_ab_regimen postop_ab_regimen '
     'int_inexc_type_spec_oth biop_pathread_oth_name biop_culture_results biop_pcr_results txfail_spec_oth txfail_watch')
add(TX, 'descriptive', 'add_new_intervention_msg')
status(TX)
add(FU, 'category', 'followup fu_phys comp_fnd persistent_disease recurrence_symptoms')
add(FU, 'date', 'recfup_dt')
cb(FU, 'comp', '1 2 3 4 5')
add(FU, 'number', 'time_res')
text(FU, 'oth_fu_phys comp_fnd_trans other_rec_symptoms')
status(FU)

# Raw code -> exported label (derived by aligning the raw CSV with the labeled XLSX, row by row)
YN = {'0': 'No', '1': 'Yes'}
COMPLETE = {'0': 'Incomplete', '1': 'Unverified', '2': 'Complete'}
POSNEG = {'0': 'negative (-)', '1': 'positive (+)', '9': 'not obtained'}
CHECK = {'0': 'Unchecked', '1': 'Checked'}
VALUE_LABELS = {
    'sex': {'F': 'Female', 'M': 'Male'},
    'country': {'USA': 'United States of America (the)', 'CAN': 'Canada', 'BEL': 'Belgium'},
    'state': {'MN': 'MN-Minnesota', 'WI': 'WI-Wisconsin', 'FL': 'FL-Florida', 'ND': 'ND-North Dakota',
              'IA': 'IA-Iowa', 'SD': 'SD-South Dakota', 'AZ': 'AZ-Arizona', 'WY': 'WY-Wyoming',
              'WA': 'WA-Washington', 'IN': 'IN-Indiana', 'NV': 'NV-Nevada', 'MT': 'MT-Montana',
              'CA': 'CA-California', 'IL': 'IL-Illinois'},
    'phys': {'1': 'ENT', '2': 'General surgery', '3': 'OMFS', '4': 'Pediatrics/Family Medicine',
             '5': 'EM/Urgent Care', '10': 'Other'},
    'idpresent': YN, 'pain': YN, 'crp_elevate': YN, 'im_cxr_nod': YN, 'genpoly': YN, 'genpoly_abnorm': YN,
    'int_abx_complete': YN, 'preop_ab': YN, 'postop_ab': YN, 'exc_skin': YN, 'int_comexc_fnm': YN,
    'int_comexc_dfg': YN, 'biop_culture': YN, 'biop_mbculture': YN, 'biop_pcr': YN, 'txfail': YN,
    'followup': YN, 'persistent_disease': YN,
    'asa': {'1': 'I', '2': 'II', '3': 'III'},
    'pe_phys': {'1': 'ENT', '2': 'ID', '4': 'Pediatrics/Family Medicine', '5': 'EM/Urgent Care', '10': 'Other'},
    'comp_prev': {'1': 'Better', '2': 'Worse', '3': 'Same', '4': 'First presentation'},
    'quant_gold': POSNEG, 'ppd': POSNEG,
    'im_type': {'1': 'US', '2': 'CT', '3': 'MRI', '4': 'CXR'},
    'int_type': {'1': 'clinical observation', '2': 'abx', '3': 'incomplete excision (biopsy)', '4': 'complete excision'},
    'int_inexc_type': {'1': 'I&D', '2': 'incision and curettage', '3': 'FNA', '4': 'incisional biopsy',
                       '5': 'excisional biopsy', '6': 'core needle', '7': 'selective neck dissection'},
    'int_inexc_type_specialty': {'1': 'Medicine/ID', '2': 'ENT', '3': 'Facial Plastics', '4': 'OMFS',
                                 '5': 'Gen Surg', '6': 'Radiology', '10': 'Other'},
    'int_comexc_stp': {'1': 'Superficial', '2': 'Total parotid', '9': 'N/A'},
    'int_comexc_subglremove': {'0': 'No', '1': 'Yes', '2': 'N/A'},
    'txfail_done': {'1': 'watchful waiting', '2': 'new intervention'},
    'fu_phys': {'1': 'ENT', '2': 'ID', '3': 'OMFS', '4': 'Pediatrics/FM', '10': 'Other'},
    'comp_fnd': {'1': 'permanent', '2': 'transient'},
    'recurrence_symptoms': {'0': 'Persistant fistula', '1': 'Persistant lymphadenopathy', '3': 'Other'},
}
for _g in GROUPS:
    VALUE_LABELS[_g + '_complete'] = COMPLETE

# REDCap field labels, copied from the labeled export (one line per field: name|||label)
LABELS_TEXT = r"""
birth_dt|||Date of Birth
sex|||Sex
race___a|||Race (choice=American Indian/Alaskan Native)
race___b|||Race (choice=Black or African American)
race___bm|||Race (choice=African American)
race___bb|||Race (choice=American Born African)
race___ba|||Race (choice=African)
race___bc|||Race (choice=Caribbean Black)
race___c|||Race (choice=White)
race___n|||Race (choice=Native Hawaiian/Pacific Islander)
race___ng|||Race (choice=Guamanian or Chamorro)
race___nh|||Race (choice=Native Hawaiian)
race___ns|||Race (choice=Samoan)
race___no|||Race (choice=Other Pacific Islander)
race___p|||Race (choice=Asian)
race___pc|||Race (choice=Chinese)
race___pb|||Race (choice=Cambodian)
race___pf|||Race (choice=Asian Filipinos)
race___pi|||Race (choice=Asian Indian)
race___pj|||Race (choice=Asian Japanese)
race___ph|||Race (choice=Asian Thailand)
race___pk|||Race (choice=Asian Korean)
race___pl|||Race (choice=Asian Laotian)
race___pp|||Race (choice=Asian Pakistani)
race___pt|||Race (choice=Asian Taiwanese)
race___pv|||Race (choice=Asian Vietnamese)
race___po|||Race (choice=Asian Other)
race___m|||Race (choice=Multiracial)
race___u|||Race (choice=Unknown)
race___x|||Race (choice=Choose Not to Disclose)
race___z|||Race (choice=Unable to Provide)
race___o|||Race (choice=Other)
country|||Country of residence
state|||State of residence
demographics_complete|||Complete?
inclusion_criteria___1|||Inclusion Criteria (choice=Positive NTM Culture)
inclusion_criteria___2|||Inclusion Criteria (choice=Necrotizing granulomas or AFB+ on path report)
inclusion_criteria___3|||Inclusion Criteria (choice=Positive PPD)
inclusion_criteria___4|||Inclusion Criteria (choice=Obvious/characteristic physical exam (nontender + erythematous or violaceous +/- fistula))
inclusion_criteria___10|||Inclusion Criteria (choice=None of the above)
inclusion_criteria_complete|||Complete?
physpresent_dt|||Date of initial presentation to any physician
phys|||What specialist?
age|||Age at time of presentation (auto-calculated)
symptoms___0|||Symptoms at presentation (choice=asymptomatic)
symptoms___1|||Symptoms at presentation (choice=fever)
symptoms___2|||Symptoms at presentation (choice=malaise)
symptoms___3|||Symptoms at presentation (choice=tenderness at site)
symptoms___4|||Symptoms at presentation (choice=fistula formation)
symptoms___5|||Symptoms at presentation (choice=non-tender swelling)
symptoms___6|||Symptoms at presentation (choice=non-tender change in skin color)
priorsymp|||How long (in months) did they have symptoms prior to original presentation
idpresent|||Did subject present to ID?
idpresent_dt|||Date of presentation to ID
comorb___1|||Comorbidities (choice=Type 1 Diabetes)
comorb___2|||Comorbidities (choice=Immunocompromised state - pathologic vs medication-induced)
comorb___3|||Comorbidities (choice=Developmental delays)
comorb___4|||Comorbidities (choice=HIV)
comorb___5|||Comorbidities (choice=History of cervicofacial radiation)
comorb___6|||Comorbidities (choice=History of chemotherapy)
comorb___7|||Comorbidities (choice=Anatomic abnormalities)
comorb___10|||Comorbidities (choice=Other)
asa|||ASA    Grade American Society of Anesthesiologists (ASA) Grading   1 A normal healthy patient   2 A patient with a mild systemic disease   3 A patient with a severe systemic disease that is not life-threatening   4 A patient with a severe systemic disease that is a constant threat to life   5 A moribund patient who is not expected to survive without the operation. The patient is not expected to survive beyond the next 24 hours without surgery   6 A brain-dead patient whose organs are being removed with the intention of transplanting them into another patient   
medical_history_upon_original_presentation_to_any_complete|||Complete?
pe_dt|||Date
pe_phys|||What specialty?
lymph___1a|||Lymph nodes affected (choice=1a)
lymph___1b|||Lymph nodes affected (choice=1b)
lymph___2a|||Lymph nodes affected (choice=2a)
lymph___2b|||Lymph nodes affected (choice=2b)
lymph___3|||Lymph nodes affected (choice=3)
lymph___4|||Lymph nodes affected (choice=4)
lymph___5|||Lymph nodes affected (choice=5)
lymph___6|||Lymph nodes affected (choice=parotid)
lymph___7|||Lymph nodes affected (choice=parapharyngeal)
lymph___8|||Lymph nodes affected (choice=retropharyngeal)
pain|||Pain
lymph_appear___1|||Appearance of infected node (choice=Nontender)
lymph_appear___2|||Appearance of infected node (choice=Tender)
lymph_appear___3|||Appearance of infected node (choice=Fluctuant)
lymph_appear___4|||Appearance of infected node (choice=Soft)
lymph_appear___5|||Appearance of infected node (choice=Firm)
lymph_appear___6|||Appearance of infected node (choice=Erythematous)
lymph_appear___7|||Appearance of infected node (choice=Fistula)
lymph_appear___8|||Appearance of infected node (choice=Violaceous skin discoloration)
comp_prev|||Overall presentation compared to previous
physical_exam_complete|||Complete?
cbc_dt|||Date of CBC
wbc|||WBC
neutr_tc|||Neutrophils - total count
neutr_pc|||Neutrophils - relative %
lymph_tc|||Lymphocytes - total count
lymph_pc|||Lymphocytes - relative %
mono_tc|||Monocytes - total count
mono_pc|||Monocytes - relative %
eosin_tc|||Eosinophils - total count
eosin_pc|||Eosinophils - relative %
baso_tc|||Basophils - total count
baso_pc|||Basophils - relative %
crp_dt|||Date of CRP lab
crp_elevate|||Inflammatory markers (CRP) elevated
quant_dt|||Date of Quantiferon Gold test
quant_gold|||Quant gold
ppd_dt|||Date of PPD test
ppd|||PPD
lab_work_at_any_time_complete|||Complete?
infec_lab_oth___1|||Other infectious testing during workup period for atypical mycobacteria (choice=Toxoplasmosis)
infec_lab_oth___2|||Other infectious testing during workup period for atypical mycobacteria (choice=Bartonella)
infec_lab_oth___3|||Other infectious testing during workup period for atypical mycobacteria (choice=Tularemia)
infec_lab_oth___4|||Other infectious testing during workup period for atypical mycobacteria (choice=BMP)
infec_lab_oth___5|||Other infectious testing during workup period for atypical mycobacteria (choice=CMP)
infec_lab_oth___6|||Other infectious testing during workup period for atypical mycobacteria (choice=Blastomycosis)
infec_lab_oth___7|||Other infectious testing during workup period for atypical mycobacteria (choice=Histoplasmosis)
infec_lab_oth___8|||Other infectious testing during workup period for atypical mycobacteria (choice=HIV)
infec_lab_oth___9|||Other infectious testing during workup period for atypical mycobacteria (choice=EBV)
infec_lab_oth___10|||Other infectious testing during workup period for atypical mycobacteria (choice=CMV)
neoplastic___1|||Testing for neoplastic process (choice=lactate)
neoplastic___2|||Testing for neoplastic process (choice=uric acid test)
neoplastic___10|||Testing for neoplastic process (choice=Other)
serology_workup_complete|||Complete?
im_type|||Type
im_dt|||Date of imaging
im_us___1|||For US, select all that apply (choice=heterogeneously echoic lymph nodes)
im_us___2|||For US, select all that apply (choice=central necrosis (cystic change ; no internal blood flow))
im_us___3|||For US, select all that apply (choice=loss of normal nodal architecture)
im_us___4|||For US, select all that apply (choice=extranodal eruption)
im_us___5|||For US, select all that apply (choice=Involvement of the skin/dermis)
im_us___6|||For US, select all that apply (choice=Involvement of parotid or submandibular gland)
im_us___7|||For US, select all that apply (choice=Calcifications)
lesion_dim1|||Largest dimension of lesion (cm)
lesion_dim2|||Second Largest dimension of lesion (cm)
im_ct___1|||For CT, select all that apply (choice=fat stranding)
im_ct___2|||For CT, select all that apply (choice=asymmetric adenopathy)
im_ct___3|||For CT, select all that apply (choice=low-density ring enhancement)
im_ct___4|||For CT, select all that apply (choice=necrotic foci)
im_ct___5|||For CT, select all that apply (choice=skin involvement)
im_ct___6|||For CT, select all that apply (choice=subcutaneous tissue involvement)
im_ct___7|||For CT, select all that apply (choice=involvement of the parotid or submandibular gland)
im_cxr_nod|||On CXR, were there pulmonary nodules
imaging_complete|||Complete?
genpoly|||Was it done (check miscellaneous tab under labs)
genpoly_abnorm|||Was it abnormal
noted_genetic_polymorphisms_complete|||Complete?
other_specialties___1|||Please list teams involved with the diagnosis and care of this patient (choice=ID)
other_specialties___2|||Please list teams involved with the diagnosis and care of this patient (choice=genetics)
other_specialties___3|||Please list teams involved with the diagnosis and care of this patient (choice=facial plastics)
other_specialties___4|||Please list teams involved with the diagnosis and care of this patient (choice=OMFS)
other_specialties___5|||Please list teams involved with the diagnosis and care of this patient (choice=General Surgery)
other_specialties___6|||Please list teams involved with the diagnosis and care of this patient (choice=ENT)
consultations_to_other_specialties_complete|||Complete?
int_type|||Type of intervention
contraind___1|||Reported contraindications to complete excision (choice=dermal necrosis)
contraind___2|||Reported contraindications to complete excision (choice=adverse cosmetic outcome)
contraind___3|||Reported contraindications to complete excision (choice=proximity of nearest node to facial nerve)
contraind___10|||Reported contraindications to complete excision (choice=other)
int_clinobs_length|||Length of time (weeks) that no intervention was employed after initial presentation
int_dt|||Date of intervention
int_abx_length|||Length of regimen
int_abx_complete|||Administered to completion?
preop_ab|||Preoperative abx use
postop_ab|||Postoperative antibiotics (immediate postop period)
exc_skin|||Did involved skin need to be removed?
int_inexc_type|||Type of incomplete excision or biopsy
int_inexc_type_specialty|||Who did procedure (specialty)
int_comexc_fnm|||Facial nerve monitoring?
int_comexc_dfg|||Dermal fat graft?
int_comexc_stp|||Superficial vs total parotid
int_comexc_subglremove|||If level 1b done, was submandibular gland also removed?
biop_loc___1|||Lymph nodes excised or biopsied (choice=Ia)
biop_loc___2|||Lymph nodes excised or biopsied (choice=Ib)
biop_loc___3|||Lymph nodes excised or biopsied (choice=IIa)
biop_loc___4|||Lymph nodes excised or biopsied (choice=IIb)
biop_loc___5|||Lymph nodes excised or biopsied (choice=III)
biop_loc___6|||Lymph nodes excised or biopsied (choice=IV)
biop_loc___7|||Lymph nodes excised or biopsied (choice=Va)
biop_loc___8|||Lymph nodes excised or biopsied (choice=Vb)
biop_loc___9|||Lymph nodes excised or biopsied (choice=VI)
biop_loc___10|||Lymph nodes excised or biopsied (choice=parotid lymph node)
biop_loc___11|||Lymph nodes excised or biopsied (choice=parapharyngeal lymph node)
biop_loc___12|||Lymph nodes excised or biopsied (choice=submandibular gland lymph node)
biop_loc___99|||Lymph nodes excised or biopsied (choice=Other)
biop_pathread_lvl1a___1|||Pathologist read for level Ia node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl1a___2|||Pathologist read for level Ia node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl1a___3|||Pathologist read for level Ia node (choice=giant cells)
biop_pathread_lvl1a___4|||Pathologist read for level Ia node (choice=AFB +)
biop_pathread_lvl1a___5|||Pathologist read for level Ia node (choice=granulation tissue)
biop_pathread_lvl1a___6|||Pathologist read for level Ia node (choice=reactive lymphadenopathy)
biop_pathread_lvl1a___7|||Pathologist read for level Ia node (choice=salivary gland tissue)
biop_pathread_lvl1a___9|||Pathologist read for level Ia node (choice=benign)
biop_pathread_lvl1b___1|||Pathologist read for level Ib node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl1b___2|||Pathologist read for level Ib node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl1b___3|||Pathologist read for level Ib node (choice=giant cells)
biop_pathread_lvl1b___4|||Pathologist read for level Ib node (choice=AFB +)
biop_pathread_lvl1b___5|||Pathologist read for level Ib node (choice=granulation tissue)
biop_pathread_lvl1b___6|||Pathologist read for level Ib node (choice=reactive lymphadenopathy)
biop_pathread_lvl1b___7|||Pathologist read for level Ib node (choice=salivary gland tissue)
biop_pathread_lvl1b___9|||Pathologist read for level Ib node (choice=benign)
biop_pathread_lvl2a___1|||Pathologist read for level IIa node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl2a___2|||Pathologist read for level IIa node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl2a___3|||Pathologist read for level IIa node (choice=giant cells)
biop_pathread_lvl2a___4|||Pathologist read for level IIa node (choice=AFB +)
biop_pathread_lvl2a___5|||Pathologist read for level IIa node (choice=granulation tissue)
biop_pathread_lvl2a___6|||Pathologist read for level IIa node (choice=reactive lymphadenopathy)
biop_pathread_lvl2a___7|||Pathologist read for level IIa node (choice=salivary gland tissue)
biop_pathread_lvl2a___9|||Pathologist read for level IIa node (choice=benign)
biop_pathread_lvl2b___1|||Pathologist read for level IIb node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl2b___2|||Pathologist read for level IIb node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl2b___3|||Pathologist read for level IIb node (choice=giant cells)
biop_pathread_lvl2b___4|||Pathologist read for level IIb node (choice=AFB +)
biop_pathread_lvl2b___5|||Pathologist read for level IIb node (choice=granulation tissue)
biop_pathread_lvl2b___6|||Pathologist read for level IIb node (choice=reactive lymphadenopathy)
biop_pathread_lvl2b___7|||Pathologist read for level IIb node (choice=salivary gland tissue)
biop_pathread_lvl2b___9|||Pathologist read for level IIb node (choice=benign)
biop_pathread_lvl3___1|||Pathologist read for level III node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl3___2|||Pathologist read for level III node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl3___3|||Pathologist read for level III node (choice=giant cells)
biop_pathread_lvl3___4|||Pathologist read for level III node (choice=AFB +)
biop_pathread_lvl3___5|||Pathologist read for level III node (choice=granulation tissue)
biop_pathread_lvl3___6|||Pathologist read for level III node (choice=reactive lymphadenopathy)
biop_pathread_lvl3___7|||Pathologist read for level III node (choice=salivary gland tissue)
biop_pathread_lvl3___9|||Pathologist read for level III node (choice=benign)
biop_pathread_lvl4___1|||Pathologist read for level IV node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl4___2|||Pathologist read for level IV node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl4___3|||Pathologist read for level IV node (choice=giant cells)
biop_pathread_lvl4___4|||Pathologist read for level IV node (choice=AFB +)
biop_pathread_lvl4___5|||Pathologist read for level IV node (choice=granulation tissue)
biop_pathread_lvl4___6|||Pathologist read for level IV node (choice=reactive lymphadenopathy)
biop_pathread_lvl4___7|||Pathologist read for level IV node (choice=salivary gland tissue)
biop_pathread_lvl4___9|||Pathologist read for level IV node (choice=benign)
biop_pathread_lvl5a___1|||Pathologist read for level Va node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl5a___2|||Pathologist read for level Va node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl5a___3|||Pathologist read for level Va node (choice=giant cells)
biop_pathread_lvl5a___4|||Pathologist read for level Va node (choice=AFB +)
biop_pathread_lvl5a___5|||Pathologist read for level Va node (choice=granulation tissue)
biop_pathread_lvl5a___6|||Pathologist read for level Va node (choice=reactive lymphadenopathy)
biop_pathread_lvl5a___7|||Pathologist read for level Va node (choice=salivary gland tissue)
biop_pathread_lvl5a___9|||Pathologist read for level Va node (choice=benign)
biop_pathread_lvl5b___1|||Pathologist read for level Vb node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl5b___2|||Pathologist read for level Vb node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl5b___3|||Pathologist read for level Vb node (choice=giant cells)
biop_pathread_lvl5b___4|||Pathologist read for level Vb node (choice=AFB +)
biop_pathread_lvl5b___5|||Pathologist read for level Vb node (choice=granulation tissue)
biop_pathread_lvl5b___6|||Pathologist read for level Vb node (choice=reactive lymphadenopathy)
biop_pathread_lvl5b___7|||Pathologist read for level Vb node (choice=salivary gland tissue)
biop_pathread_lvl5b___9|||Pathologist read for level Vb node (choice=benign)
biop_pathread_lvl6___1|||Pathologist read for level VI node (choice=necrotizing/caseating granulomas)
biop_pathread_lvl6___2|||Pathologist read for level VI node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_lvl6___3|||Pathologist read for level VI node (choice=giant cells)
biop_pathread_lvl6___4|||Pathologist read for level VI node (choice=AFB +)
biop_pathread_lvl6___5|||Pathologist read for level VI node (choice=granulation tissue)
biop_pathread_lvl6___6|||Pathologist read for level VI node (choice=reactive lymphadenopathy)
biop_pathread_lvl6___7|||Pathologist read for level VI node (choice=salivary gland tissue)
biop_pathread_lvl6___9|||Pathologist read for level VI node (choice=benign)
biop_pathread_pot___1|||Pathologist read for parotid node (choice=necrotizing/caseating granulomas)
biop_pathread_pot___2|||Pathologist read for parotid node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_pot___3|||Pathologist read for parotid node (choice=giant cells)
biop_pathread_pot___4|||Pathologist read for parotid node (choice=AFB +)
biop_pathread_pot___5|||Pathologist read for parotid node (choice=granulation tissue)
biop_pathread_pot___6|||Pathologist read for parotid node (choice=reactive lymphadenopathy)
biop_pathread_pot___7|||Pathologist read for parotid node (choice=salivary gland tissue)
biop_pathread_pot___9|||Pathologist read for parotid node (choice=benign)
biop_pathread_pph___1|||Pathologist read for parapharyngeal node (choice=necrotizing/caseating granulomas)
biop_pathread_pph___2|||Pathologist read for parapharyngeal node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_pph___3|||Pathologist read for parapharyngeal node (choice=giant cells)
biop_pathread_pph___4|||Pathologist read for parapharyngeal node (choice=AFB +)
biop_pathread_pph___5|||Pathologist read for parapharyngeal node (choice=granulation tissue)
biop_pathread_pph___6|||Pathologist read for parapharyngeal node (choice=reactive lymphadenopathy)
biop_pathread_pph___7|||Pathologist read for parapharyngeal node (choice=salivary gland tissue)
biop_pathread_pph___9|||Pathologist read for parapharyngeal node (choice=benign)
biop_pathread_smg___1|||Pathologist read for submandibular gland node (choice=necrotizing/caseating granulomas)
biop_pathread_smg___2|||Pathologist read for submandibular gland node (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_smg___3|||Pathologist read for submandibular gland node (choice=giant cells)
biop_pathread_smg___4|||Pathologist read for submandibular gland node (choice=AFB +)
biop_pathread_smg___5|||Pathologist read for submandibular gland node (choice=granulation tissue)
biop_pathread_smg___6|||Pathologist read for submandibular gland node (choice=reactive lymphadenopathy)
biop_pathread_smg___7|||Pathologist read for submandibular gland node (choice=salivary gland tissue)
biop_pathread_smg___9|||Pathologist read for submandibular gland node (choice=benign)
biop_pathread_oth___1|||Pathologist read for other specimen (choice=necrotizing/caseating granulomas)
biop_pathread_oth___2|||Pathologist read for other specimen (choice=nonnecrotizing/noncaseating granulomas)
biop_pathread_oth___3|||Pathologist read for other specimen (choice=giant cells)
biop_pathread_oth___4|||Pathologist read for other specimen (choice=AFB +)
biop_pathread_oth___5|||Pathologist read for other specimen (choice=granulation tissue)
biop_pathread_oth___6|||Pathologist read for other specimen (choice=reactive lymphadenopathy)
biop_pathread_oth___7|||Pathologist read for other specimen (choice=salivary gland tissue)
biop_pathread_oth___8|||Pathologist read for other specimen (choice=benign)
biop_culture|||Was a culture done
biop_mbculture|||Was a mycobacterial culture done
biop_pcr|||Was PCR (broad range) done
txfail|||Treatment failure
txfail_spec___1|||Specify treatment failure (choice=progression of LAD size)
txfail_spec___2|||Specify treatment failure (choice=progression of fistula)
txfail_spec___3|||Specify treatment failure (choice=progression of discoloration)
txfail_spec___4|||Specify treatment failure (choice=overall lack of improvement)
txfail_spec___5|||Specify treatment failure (choice=new LAD)
txfail_spec___99|||Specify treatment failure (choice=other)
txfail_done|||What was done with failure
interventionsmanagement_complete|||Complete?
followup|||Has patient had follow-up appointment since treatment?
fu_phys|||What specialty?
recfup_dt|||Date of most recent follow up
comp___1|||Complications (at any time during treatment) (choice=medication side effects)
comp___2|||Complications (at any time during treatment) (choice=fistula)
comp___3|||Complications (at any time during treatment) (choice=unsatisfactory scarring)
comp___4|||Complications (at any time during treatment) (choice=facial nerve weakness)
comp___5|||Complications (at any time during treatment) (choice=Freys syndrome)
comp_fnd|||If facial nerve weakness, specify
persistent_disease|||Evidence of persistent/recurrent disease
recurrence_symptoms|||What symptoms?
time_res|||Duration of disease - from time of presentation to last known disease identification
at_date_of_last_followup_complete|||Complete?
"""
LABELS = dict(line.split('|||', 1) for line in LABELS_TEXT.strip().splitlines())
# The 28 free-text fields added in the raw export have no label in the CSV; they are labeled 'Free text'.

# Free-text fields whose values are never listed in the outputs
WITHHOLD = {'city', 'zipcode', 'im_radread'}

UNITS = {'age': 'years', 'priorsymp': 'months', 'int_clinobs_length': 'weeks',
         'int_abx_length': 'months', 'time_res': 'months', 'lesion_dim1': 'cm', 'lesion_dim2': 'cm'}
for key in 'wbc neutr_tc lymph_tc mono_tc eosin_tc baso_tc'.split(): UNITS[key] = '10^9/L'
for key in 'neutr_pc lymph_pc mono_pc eosin_pc baso_pc'.split(): UNITS[key] = '%'
NOTES = {'time_res': 'Presentation to last known disease identification; not confirmed healing or time since treatment.',
         'biop_mbculture': 'Culture performed, not culture positive.',
         'txfail': 'Outcome for this intervention instance.',
         'comp': 'Documented at last follow-up; not attributed to an individual intervention.',
         'persistent_disease': 'Patient-level last-follow-up outcome; not intervention-specific.',
         'inclusion_criteria': 'Checkboxes are not test results. No records are excluded by this script.',
         'birth_dt': 'Completeness only; birth dates are not exported by this script.',
         'biop_culture_results': 'Free text, not a coded result. Review values before classifying NTM-positive; blank is not negative.',
         'biop_pcr_results': 'Free text, not a coded result. Review values before classifying NTM-positive; blank is not negative.',
         'city': 'Identifier; completeness only, values not listed.',
         'zipcode': 'Identifier; completeness only, values not listed.',
         'im_radread': 'Long radiology report text; completeness only, values not listed.'}

# Branches use exact decoded labels (not the REDCap numeric choice codes).
# Each predicate is ANDed; a missing parent makes eligibility unknown unless
# another predicate already rules the row out. Checkboxes use parent-group rules.
RULES = {}


def branch(fields, *predicates):
    RULES.update({f: predicates for f in fields.split()})


def pred(field, *labels): return field, labels


us = pred('country', 'United States of America (the)')
branch('state zipcode', us)
branch('oth_race', pred('race___o', 'Checked'))
branch('country_oth', pred('country', 'Other'))
branch('oth_phys', pred('phys', 'Other'))
branch('idpresent_dt', pred('idpresent', 'Yes'))
branch('comorb_aa', pred('comorb___7', 'Checked'))
branch('comorb_oth', pred('comorb___10', 'Checked'))
branch('pe_oth_phys', pred('pe_phys', 'Other'))
branch('neoplastic_oth', pred('neoplastic___10', 'Checked'))
branch('im_us lesion_dim1 lesion_dim2', pred('im_type', 'US'))
branch('im_ct', pred('im_type', 'CT'))
branch('im_cxr_nod', pred('im_type', 'CXR'))
branch('genpoly_abnorm', pred('genpoly', 'Yes'))
branch('genpoly_abnorm_spec', pred('genpoly_abnorm', 'Yes'))
obs, abx, inc, full = 'clinical observation', 'abx', 'incomplete excision (biopsy)', 'complete excision'
surg = pred('int_type', inc, full)
all_tx = pred('int_type', obs, abx, inc, full)
branch('contraind', pred('int_type', obs, abx, inc))
branch('contraind_oth', pred('int_type', obs, abx, inc), pred('contraind___10', 'Checked'))
branch('int_clinobs_length int_clinobs_rat', pred('int_type', obs))
branch('int_dt int_rat', pred('int_type', abx, inc, full))
branch('int_abx_regimen int_abx_length int_abx_complete', pred('int_type', abx))
branch('int_abx_stop', pred('int_type', abx), pred('int_abx_complete', 'No'))
branch('preop_ab postop_ab exc_skin int_inexc_type_specialty biop_loc biop_culture biop_pcr', surg)
branch('preop_ab_regimen', surg, pred('preop_ab', 'Yes'))
branch('postop_ab_regimen', surg, pred('postop_ab', 'Yes'))
branch('int_inexc_type', pred('int_type', inc))
branch('int_inexc_type_spec_oth', surg, pred('int_inexc_type_specialty', 'Other'))
branch('int_comexc_fnm int_comexc_dfg int_comexc_stp int_comexc_subglremove', pred('int_type', full))
for site, code in zip(PATH_SITES, [*range(1, 13), 99]):
    branch('biop_pathread_' + site, surg, pred(f'biop_loc___{code}', 'Checked'))
branch('biop_pathread_oth_name', surg, pred('biop_loc___99', 'Checked'))
branch('biop_mbculture biop_culture_results', surg, pred('biop_culture', 'Yes'))
branch('biop_pcr_results', surg, pred('biop_pcr', 'Yes'))
branch('txfail', all_tx)
fail = pred('txfail', 'Yes')
branch('txfail_spec txfail_done add_new_intervention_msg', all_tx, fail)
branch('txfail_spec_oth', all_tx, fail, pred('txfail_spec___99', 'Checked'))
branch('txfail_watch', all_tx, fail, pred('txfail_done', 'watchful waiting'))
followed = pred('followup', 'Yes')
branch('recfup_dt comp persistent_disease', followed)
branch('oth_fu_phys', pred('fu_phys', 'Other'))
branch('comp_fnd', followed, pred('comp___4', 'Checked'))
branch('comp_fnd_trans', followed, pred('comp___4', 'Checked'), pred('comp_fnd', 'transient'))
branch('recurrence_symptoms', followed, pred('persistent_disease', 'Yes'))
branch('other_rec_symptoms', followed, pred('persistent_disease', 'Yes'), pred('recurrence_symptoms', 'Other'))

YES_NO = {'Yes', 'No'}
PARENT_LEVELS = {k: YES_NO for k in ('idpresent', 'genpoly', 'genpoly_abnorm', 'int_abx_complete',
                                     'preop_ab', 'postop_ab', 'biop_culture', 'biop_pcr', 'txfail', 'followup',
                                     'persistent_disease')}
PARENT_LEVELS.update(im_type={'US', 'CT', 'MRI', 'CXR'}, int_type={obs, abx, inc, full},
                     comp_fnd={'permanent', 'transient'}, txfail_done={'watchful waiting', 'new intervention'})
LEVELS = {k: ('No', 'Yes') for k in ('idpresent', 'pain', 'crp_elevate', 'im_cxr_nod', 'genpoly', 'genpoly_abnorm',
                                     'int_abx_complete', 'preop_ab', 'postop_ab', 'exc_skin', 'int_comexc_fnm',
                                     'int_comexc_dfg', 'biop_culture', 'biop_mbculture', 'biop_pcr', 'txfail',
                                     'followup', 'persistent_disease')}
LEVELS.update({'sex': ('Female', 'Male'), 'int_type': (obs, abx, inc, full), 'im_type': ('US', 'CT', 'MRI', 'CXR'),
               'ppd': ('positive (+)', 'negative (-)', 'not obtained'),
               'quant_gold': ('positive (+)', 'negative (-)', 'not obtained'),
               'comp_fnd': ('permanent', 'transient'), 'txfail_done': ('watchful waiting', 'new intervention')})
for form in GROUPS: LEVELS[form + '_complete'] = ('Incomplete', 'Unverified', 'Complete')


def clean(x):
    if pd.isna(x): return pd.NA
    if isinstance(x, str): return x.strip() or pd.NA
    return x


def date_value(x):
    if isinstance(x, date): return pd.Timestamp(x)
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return pd.to_datetime(x, unit='D', origin='1899-12-30', errors='coerce')
    for fmt in ('%Y-%m-%d', '%m/%d/%Y', '%Y-%m-%d %H:%M:%S', '%m/%d/%y'):
        parsed = pd.to_datetime(x, format=fmt, errors='coerce')
        if pd.notna(parsed): return parsed
    return pd.NaT


def val(frame, key):
    return frame[FIELDS[key][2]]


def eligibility(frame, field):
    parent = field.split('___')[0]
    result = pd.Series(True, index=frame.index, dtype='boolean')
    for key, allowed in RULES.get(parent, ()):
        values = val(frame, key)
        verdict = values.isin(allowed).astype('boolean')
        known = {'Checked', 'Unchecked'} if '___' in key else PARENT_LEVELS.get(key)
        bad = values.isna() | (~values.isin(known) if known else False)
        result &= verdict.mask(bad, pd.NA)
    return result


def pct(n, d): return round(100 * n / d, 2) if d else None


def label(col): return LABELS.get(col, '') if col is not None else ''


def write_csv(path, rows):
    if not rows: return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            # Keep unexpected text values from becoming formulas in Excel.
            writer.writerow({k: ("'" + v if isinstance(v, str) and v[:1] in ('=', '+', '-', '@') else v)
                             for k, v in row.items()})


def read_raw(source):
    for enc in ('utf-8-sig', 'cp1252'):
        try:
            return pd.read_csv(source, dtype=str, keep_default_na=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise SystemExit('Could not decode the CSV as UTF-8 or Windows-1252. No results written.')


def decode(data):
    """Turn raw REDCap codes into the exported labels. Unknown codes are kept as-is (and show up as unexpected)."""
    for col in data.columns:
        mapping = CHECK if '___' in col else VALUE_LABELS.get(col)
        if mapping:
            data[col] = data[col].map(lambda v, m=mapping: v if pd.isna(v) else m.get(str(v), v))
    return data


def run(source, out):
    raw = read_raw(source)
    expected = set(KEYS) | {c for _, _, c in FIELDS.values() if c}
    actual = set(raw.columns)
    if actual != expected:
        raise SystemExit('CSV columns differ from the 2026-12-06 1834 raw export. No results written.\n'
                         f'  In CSV but not in schema: {sorted(actual - expected)}\n'
                         f'  In schema but not in CSV: {sorted(expected - actual)}\n'
                         'Update FIELDS for the new layout.')
    assert sum('___' not in key for key in FIELDS) == 137
    data = raw.apply(lambda s: s.map(clean)).dropna(how='all').copy()
    if data['record_id'].isna().any(): raise SystemExit('A nonempty row is missing Record ID. No results written.')
    instruments = data['redcap_repeat_instrument'].fillna('')
    extra = set(instruments) - {rep for rep, _ in GROUPS.values()}
    if extra: raise SystemExit(f'Unexpected repeat instrument(s): {sorted(extra)}')
    data = decode(data)
    frames = {rep: data.loc[instruments.eq(rep)] for rep, _ in GROUPS.values()}
    base, repeats = frames[''], data.loc[instruments.ne('')]
    if base['record_id'].duplicated().any() or base['redcap_repeat_instance'].notna().any():
        raise SystemExit('Invalid or duplicate patient-base rows. No results written.')
    rkeys = ['record_id', 'redcap_repeat_instrument', 'redcap_repeat_instance']
    if (repeats['redcap_repeat_instance'].isna().any() or repeats.duplicated(rkeys).any()
            or not repeats['record_id'].isin(base['record_id']).all()):
        raise SystemExit('Missing or duplicate repeat keys, or repeat rows without a patient-base row. No results written.')
    summary, levels, text_rows = [], [], []
    for field, (group, kind, col) in FIELDS.items():
        parent = field.split('___')[0]
        rep, unit = GROUPS[group]
        frame = frames[rep]
        options = [opt for opt in FIELDS if opt.startswith(field + '___')] if kind == 'checkbox' else []
        field_label = label(col)
        if options: field_label = label(FIELDS[options[0]][2]).split(' (choice=', 1)[0]
        if kind == 'text' and not field_label: field_label = 'Free text'
        row = dict(instrument=group, field=field, field_label=field_label, type=kind, unit_of_analysis=unit,
                   measurement_unit=UNITS.get(field, ''), n_in_instrument=len(frame),
                   n_unique_patients_in_instrument=frame['record_id'].nunique(), notes=NOTES.get(parent, ''))
        if kind == 'descriptive':
            row['status'] = 'Descriptive only; no data collected'
            summary.append(row); continue
        eligible = eligibility(frame, field)
        yes = eligible.fillna(False)
        no = (~eligible).fillna(False)
        row.update(status='Exported', n_applicable=int(yes.sum()), n_not_applicable=int(no.sum()),
                   n_applicability_unknown=int(eligible.isna().sum()))
        if options:
            values = frame[[FIELDS[k][2] for k in options]]
            v = values.loc[yes]
            any_filled = v.notna().any(axis=1)
            any_checked = v.eq('Checked').fillna(False).any(axis=1)
            all_unchecked = v.eq('Unchecked').fillna(False).all(axis=1)
            row.update(n_missing=int((~any_filled).sum()), n_nonblank=int(any_filled.sum()),
                       n_any_checked=int(any_checked.sum()), n_all_options_unchecked=int(all_unchecked.sum()),
                       n_partial_or_unrecognized_no_check=int((any_filled & ~any_checked & ~all_unchecked).sum()),
                       n_filled_outside_branch=int(values.loc[no].notna().any(axis=1).sum()),
                       n_filled_with_unknown_branch=int(values.loc[eligible.isna()].notna().any(axis=1).sum()))
            # An all-unchecked checkbox set is not proof of clinical absence.
            summary.append(row); continue
        values = val(frame, field)
        v = values.loc[yes].dropna()
        row.update(n_missing=int(yes.sum() - len(v)), n_nonblank=len(v),
                   n_filled_outside_branch=int(values.loc[no].notna().sum()),
                   n_filled_with_unknown_branch=int(values.loc[eligible.isna()].notna().sum()))
        if kind == 'number':
            num = pd.to_numeric(v, errors='coerce').replace([float('inf'), float('-inf')], float('nan')).dropna()
            row.update(n_valid=len(num), n_invalid=len(v) - len(num))
            if len(num):
                row.update(mean=num.mean(), sd=num.std(ddof=1) if len(num) > 1 else None,
                           median=num.median(), q1=num.quantile(.25), q3=num.quantile(.75),
                           min=num.min(), max=num.max())
        elif kind == 'date':
            dt = pd.to_datetime(v.map(date_value), errors='coerce').dropna()
            row.update(n_valid=len(dt), n_invalid=len(v) - len(dt))
            if len(dt) and field != 'birth_dt':
                row.update(earliest=dt.min().date().isoformat(), latest=dt.max().date().isoformat())
        elif kind == 'option':
            counts = v.value_counts()
            checked, unchecked = int(counts.get('Checked', 0)), int(counts.get('Unchecked', 0))
            denom = checked + unchecked
            row.update(n_valid=denom, n_invalid=len(v) - denom, n_checked=checked, n_unchecked=unchecked,
                       pct_checked_of_valid=pct(checked, denom))
        elif kind == 'text':
            withheld = field in WITHHOLD
            norm = v.map(lambda s: ' '.join(str(s).split()).lower())
            row.update(n_valid=len(v), n_unique_entries=int(norm.nunique()),
                       max_characters=int(v.astype(str).str.len().max()) if len(v) else None,
                       values_listed='no (withheld)' if withheld else 'yes')
            if not withheld and len(v):
                grouped = pd.DataFrame({'key': norm, 'orig': v.astype(str), 'rid': frame.loc[v.index, 'record_id']})
                for _, g in grouped.groupby('key'):
                    text_rows.append(dict(instrument=group, field=field, field_label=field_label,
                                          value=g['orig'].mode().iloc[0][:500], n_entries=len(g),
                                          n_unique_patients=g['rid'].nunique()))
        elif kind == 'category':
            counts = v.value_counts()
            expected_levels = LEVELS.get(field, ())
            order = dict.fromkeys([*expected_levels, *counts.index])
            # The frequency denominator is all applicable nonblank responses.
            row['n_unexpected_label'] = (int(sum(counts.get(k, 0) for k in counts.index if k not in expected_levels))
                                         if expected_levels else None)
            for k in order:
                count = int(counts.get(k, 0))
                levels.append(dict(instrument=group, field=field, field_label=field_label, unit_of_analysis=unit,
                                   level=k, n=count, denominator_nonblank=len(v),
                                   pct_of_nonblank=pct(count, len(v))))
        summary.append(row)
    text_rows.sort(key=lambda r: (r['field'], -r['n_entries'], r['value'].lower()))
    tx = frames[GROUPS[TX][0]]
    tx_type, tx_fail = val(tx, 'int_type'), val(tx, 'txfail')
    failure = []
    for typ in (*LEVELS['int_type'], '[blank]', '[unexpected]'):
        mask = (tx_type.isna() if typ == '[blank]' else
                (~tx_type.isin(LEVELS['int_type']) & tx_type.notna()) if typ == '[unexpected]' else
                tx_type.eq(typ).fillna(False))
        response = tx_fail.loc[mask]
        y, n = int(response.isin(['Yes']).sum()), int(response.isin(['No']).sum())
        failure.append(dict(intervention_type=typ, n_instances=len(response),
                            n_unique_patients=tx.loc[mask, 'record_id'].nunique(),
                            n_failure_yes=y, n_failure_no=n, n_blank=int(response.isna().sum()),
                            n_unrecognized=int(response.notna().sum()) - y - n, denominator_yes_or_no=y + n,
                            pct_failure=pct(y, y + n) if typ in LEVELS['int_type'] else None))
    overview = []
    for rep, frame in frames.items():
        overview.append(dict(row_type=rep or 'Patient base', n_rows=len(frame),
                             n_unique_patients=frame['record_id'].nunique()))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [('variable_summary', summary), ('categorical_levels', levels),
                       ('text_field_values', text_rows), ('intervention_failure', failure),
                       ('row_counts', overview)]:
        write_csv(out / (name + '.csv'), rows)
    print(f'Wrote 5 summary files to {out.resolve()}')
    print(f'Patient rows: {len(base):,}; repeated rows: {len(repeats):,}. No cohort exclusions applied.')


def find_source(parser):
    here = Path(__file__).resolve().parent
    for folder in (here, DEFAULT_DIR):
        if folder.is_dir():
            matches = sorted(p for p in folder.glob(PATTERN) if p.is_file() and not p.name.startswith('~$'))
            if len(matches) == 1: return matches[0]
            if len(matches) > 1:
                parser.error('More than one raw CSV found in ' + str(folder) + '. Pass the exact CSV path as the first argument.')
    parser.error('Could not find the raw CSV. Put it next to this script or pass its full path as the first argument.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('csv', type=Path, nargs='?', help='Optional explicit path to the exact raw CSV export')
    parser.add_argument('--out-dir', type=Path, help='Defaults to 01_redcap_summary next to the CSV')
    args = parser.parse_args()
    source = find_source(parser) if args.csv is None else args.csv.expanduser()
    if not source.is_file(): parser.error(f'CSV not found: {source}')
    run(source, args.out_dir.expanduser() if args.out_dir else source.parent / '01_redcap_summary')


if __name__ == '__main__':
    main()



















"""Draw per-variable charts from the REDCap summary CSVs written by ntm_redcap_summary.py.

Run:  python ntm_redcap_charts.py            (uses .\\01_redcap_summary)
      python ntm_redcap_charts.py "C:\\path\\to\\01_redcap_summary"

Free-text fields get a chart of their most common entries (city, zipcode and im_radread
show completeness only, because their values are not listed in the summary).
"""

import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TOP_N = 12   # most common entries shown for each free-text field


def read_csv(path):
    if not path.exists(): return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def unquote(value):
    # The summary script prefixes text that starts with = + - @ with an apostrophe for Excel safety.
    return value[1:] if value[:2] in ("'=", "'+", "'-", "'@") else value


def count(row, key):
    return int(float(row.get(key) or 0))


def fmt(value):
    return f'{float(value):.4g}' if value not in (None, '') else 'NA'


def bars(ax, labels, values, annotations=None):
    positions = range(len(labels))
    rects = ax.barh(positions, values)
    ax.set_yticks(positions, [fill(str(x), 45) for x in labels])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.4 * max([1, *values]))
    ax.bar_label(rects, labels=annotations or [f'{v:,}' for v in values], padding=4)
    ax.set_xlabel('Count')


def chart(row, levels, texts, path):
    kind = row['type']
    n = lambda key: count(row, key)
    nrows = len(levels) if kind == 'category' else min(len(texts), TOP_N) if kind == 'text' else 0
    fig, ax = plt.subplots(figsize=(11, max(3.8, 2.8 + .5 * nrows)))
    detail = ''
    if kind == 'number' and n('n_valid'):
        keys = {'whislo': 'min', 'q1': 'q1', 'med': 'median', 'q3': 'q3', 'whishi': 'max', 'mean': 'mean'}
        stats = {k: float(row[v]) for k, v in keys.items()}
        ax.bxp([stats], vert=False, showmeans=True, showfliers=False)
        ax.set_yticks([])
        ax.set_xlabel(row['measurement_unit'] or 'Value')
        detail = (f'Valid n={n("n_valid"):,} | Mean={fmt(row["mean"])} | SD={fmt(row["sd"])} | '
                  f'Median={fmt(row["median"])} | Q1 to Q3={fmt(row["q1"])} to {fmt(row["q3"])}\n'
                  f'Min to max={fmt(row["min"])} to {fmt(row["max"])} (whiskers) | '
                  f'Triangle = mean | Invalid n={n("n_invalid"):,}')
    elif kind == 'category' and levels:
        values = [int(x['n']) for x in levels]
        bars(ax, [x['level'] for x in levels], values,
             [f'{v:,} ({x["pct_of_nonblank"]}%)' if x['pct_of_nonblank'] else f'{v:,}' for x, v in zip(levels, values)])
        detail = (f'Percentages use {n("n_nonblank"):,} applicable nonblank responses.'
                  if n('n_nonblank') else 'No applicable nonblank responses.')
    elif kind == 'text':
        if texts:
            top = sorted(texts, key=lambda r: -int(r['n_entries']))[:TOP_N]
            bars(ax, [unquote(x['value'])[:90] for x in top], [int(x['n_entries']) for x in top])
            ax.set_xlabel('Entries')
            detail = (f'Top {len(top)} of {n("n_unique_entries"):,} distinct entries '
                      f'(case and spacing ignored in grouping; displayed spelling is the most common one).')
        else:
            bars(ax, ['Filled', 'Blank'], [n('n_nonblank'), n('n_missing')])
            detail = ('Values not listed (identifier or long report text); completeness only.'
                      if row.get('values_listed', '').startswith('no') else 'No entries.')
    elif kind == 'option':
        bars(ax, ['Checked', 'Unchecked', 'Blank', 'Unrecognized'],
             [n(k) for k in ('n_checked', 'n_unchecked', 'n_missing', 'n_invalid')])
        detail = (f'{row["pct_checked_of_valid"]}% checked among {n("n_valid"):,} valid responses.'
                  if n('n_valid') else 'No valid checkbox responses.')
    elif kind == 'checkbox':
        bars(ax, ['At least one checked', 'All options unchecked', 'Partial/unrecognized, none checked', 'All blank'],
             [n(k) for k in ('n_any_checked', 'n_all_options_unchecked', 'n_partial_or_unrecognized_no_check', 'n_missing')])
        detail = 'All unchecked is not proof of clinical absence.'
    elif kind == 'date':
        bars(ax, ['Valid dates', 'Blank', 'Invalid'], [n('n_valid'), n('n_missing'), n('n_invalid')])
        if row.get('earliest'):
            detail = f'Date range: {row["earliest"]} to {row["latest"]}.'
    elif kind == 'id':
        bars(ax, ['Present', 'Blank'], [n('n_nonblank'), n('n_missing')])
    elif kind == 'number':
        bars(ax, ['Blank', 'Invalid'], [n('n_missing'), n('n_invalid')])
        detail = 'No valid numeric values.'
    else:
        ax.set_axis_off()
        ax.text(.5, .5, 'No applicable nonblank responses', ha='center', va='center', transform=ax.transAxes)
    field_label = row['field_label']
    ax.set_title(fill(row['field'] + (': ' + field_label if field_label else ''), 94))
    footer = (f'Unit: {row["unit_of_analysis"]} | Applicable: {n("n_applicable"):,} | '
              f'Blank: {n("n_missing"):,} | Not applicable: {n("n_not_applicable"):,} | '
              f'Applicability unknown: {n("n_applicability_unknown"):,}')
    extra = '\n'.join(filter(None, [detail, fill(row.get('notes', ''), 120)]))
    fig.text(.5, .025, footer + ('\n' + extra if extra else ''), ha='center', va='bottom', fontsize=8)
    fig.tight_layout(rect=(0, .08 + .04 * len(extra.splitlines()), 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


PAGE = """<!doctype html><meta charset="utf-8"><title>NTM variable charts</title>
<style>body{font:16px system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}details{margin:.8rem 0}li{margin:.35rem 0}input{padding:.5rem;width:min(34rem,90%)}[hidden]{display:none}</style>
<h1>NTM variable charts</h1><p>Search by REDCap field or label, or expand an instrument.</p>
<label>Find a variable <input id="q" type="search" placeholder="Try ppd, age, txfail"></label>
"""
SEARCH = """<script>
const q = document.querySelector('#q');
q.addEventListener('input', () => {
  const term = q.value.trim().toLowerCase();
  for (const section of document.querySelectorAll('details')) {
    let found = false;
    for (const item of section.querySelectorAll('li')) {
      item.hidden = !item.textContent.toLowerCase().includes(term);
      found = found || !item.hidden;
    }
    section.hidden = !found;
    section.open = Boolean(term) && found;
  }
});
</script>"""


def plot_summaries(summary_dir):
    summary_dir = Path(summary_dir)
    fields = read_csv(summary_dir / 'variable_summary.csv')
    if not fields: raise SystemExit(f'variable_summary.csv not found in {summary_dir}. Run ntm_redcap_summary.py first.')
    levels = defaultdict(list)
    for row in read_csv(summary_dir / 'categorical_levels.csv'):
        levels[row['field']].append(row)
    texts = defaultdict(list)
    for row in read_csv(summary_dir / 'text_field_values.csv'):
        texts[row['field']].append(row)
    out = summary_dir / 'plots'
    out.mkdir(exist_ok=True)
    groups = defaultdict(list)
    total = 0
    for row in fields:
        key, status = row['field'], row['status']
        if status == 'Exported':
            filename = key + '.png'
            chart(row, levels[key], texts[key], out / filename)
            view = f'<a href="{escape(filename)}">Open chart</a>'
            total += 1
        else:
            view = escape(status)
        groups[row['instrument']].append(f'<li><code>{escape(key)}</code> {escape(row["field_label"])} | {view}</li>')
    sections = []
    for instrument, items in groups.items():
        sections.append(f'<details><summary>{escape(instrument.replace("_", " ").title())}</summary><ul>'
                        + ''.join(items) + '</ul></details>')
    (out / 'index.html').write_text(PAGE + '\n'.join(sections) + SEARCH, encoding='utf-8')
    print(f'Generated {total} charts. Open {out / "index.html"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('summary_dir', type=Path, nargs='?', default=Path('01_redcap_summary'))
    plot_summaries(parser.parse_args().summary_dir)
