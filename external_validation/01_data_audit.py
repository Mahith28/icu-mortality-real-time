import os
import gzip
import pandas as pd
BASE_DIR="/home/mahith/Datasets/eICU/physionet.org/files/eicu-crd/2.0"
OUTPUT_FILE="/home/mahith/BDA_PROJECT/Model/external_validation/results/audit.txt"
TABLES=["patient.csv.gz","vitalPeriodic.csv.gz","vitalAperiodic.csv.gz","lab.csv.gz","physicalExam.csv.gz","nurseCharting.csv.gz","apachePatientResult.csv.gz","apacheApsVar.csv.gz","apachePredVar.csv.gz"]
def inspect_table(filename):
    path=os.path.join(BASE_DIR,filename)
    if not os.path.exists(path):
        return f"\n{filename}\nFILE NOT FOUND\n"
    try:
        with gzip.open(path,"rt",encoding="utf-8",errors="replace") as f:
            columns=f.readline().strip().split(",")
        df=pd.read_csv(path,nrows=5,low_memory=False)
        lines=[f"\n{filename}",f"Columns: {len(columns)}",f"Sample rows: {len(df)}","Column names:"]
        lines.extend(columns)
        return "\n".join(lines)
    except Exception as e:
        return f"\n{filename}\nREAD ERROR: {type(e).__name__}: {e}\n"
os.makedirs(os.path.dirname(OUTPUT_FILE),exist_ok=True)
lines=["eICU-CRD data audit",f"Dataset path: {BASE_DIR}",""]
for filename in TABLES:
    lines.append(inspect_table(filename))
patient_path=os.path.join(BASE_DIR,"patient.csv.gz")
if os.path.exists(patient_path):
    try:
        patient_columns=pd.read_csv(patient_path,nrows=0).columns.tolist()
        required_columns=["patientunitstayid","uniquepid","hospitalid","unitdischargeoffset","unitdischargestatus","hospitaldischargeoffset","hospitaldischargestatus","age","gender","ethnicity"]
        missing_columns=[column for column in required_columns if column not in patient_columns]
        if missing_columns:
            lines.extend(["","Patient table error",f"Missing columns: {missing_columns}"])
        else:
            patient=pd.read_csv(patient_path,usecols=required_columns,low_memory=False)
            patient["icu_mortality_label"]=patient["unitdischargestatus"].astype(str).eq("Expired").astype(int)
            patient["hospital_mortality_label"]=patient["hospitaldischargestatus"].astype(str).eq("Expired").astype(int)
            age_str=patient["age"].astype(str)
            age_missing=patient["age"].isna().sum()
            age_masked_89=(age_str=="> 89").sum()
            non_numeric_age=patient["age"][~patient["age"].isna() & ~age_str.str.match(r"^\d+$") & (age_str!="> 89")]
            numeric_age=(age_str.str.match(r"^\d+$")).sum()
            age_bucket_total=age_missing+age_masked_89+len(non_numeric_age)+numeric_age
            stays_per_patient=patient.groupby("uniquepid")["patientunitstayid"].nunique()
            offset_inversions=(patient["hospitaldischargeoffset"]<patient["unitdischargeoffset"]).sum()
            lines.extend([
                "",
                "Patient table summary",
                f"Rows: {len(patient)}",
                f"Unique patientunitstayid: {patient['patientunitstayid'].nunique()}",
                f"Unique uniquepid: {patient['uniquepid'].nunique()}",
                f"Unique hospitalid: {patient['hospitalid'].nunique()}",
                f"Duplicate patientunitstayid: {patient['patientunitstayid'].duplicated().sum()}",
                f"Patients with >1 stay: {(stays_per_patient>1).sum()}",
                f"Maximum stays for one patient: {stays_per_patient.max()}",
                f"Missing age: {age_missing}",
                f"Masked age > 89: {age_masked_89}",
                f"Other non-numeric age values: {non_numeric_age.value_counts(dropna=False).to_dict()}",
                f"Age bucket total: {age_bucket_total}",
                f"Age bucket check: {'PASS' if age_bucket_total==len(patient) else 'FAIL'}",
                f"Missing gender: {patient['gender'].isna().sum()}",
                f"Missing ethnicity: {patient['ethnicity'].isna().sum()}",
                f"ICU discharge statuses: {patient['unitdischargestatus'].value_counts(dropna=False).to_dict()}",
                f"Hospital discharge statuses: {patient['hospitaldischargestatus'].value_counts(dropna=False).to_dict()}",
                f"ICU mortality labels: {patient['icu_mortality_label'].value_counts(dropna=False).to_dict()}",
                f"Hospital mortality labels: {patient['hospital_mortality_label'].value_counts(dropna=False).to_dict()}",
                f"ICU mortality prevalence: {patient['icu_mortality_label'].mean():.6f}",
                f"Hospital mortality prevalence: {patient['hospital_mortality_label'].mean():.6f}",
                f"Missing unitdischargeoffset: {patient['unitdischargeoffset'].isna().sum()}",
                f"Missing hospitaldischargeoffset: {patient['hospitaldischargeoffset'].isna().sum()}",
                f"Hospital/ICU offset inversions (excl. missing): {offset_inversions}"
            ])
    except Exception as e:
        lines.extend(["","Patient table read error",f"{type(e).__name__}: {e}"])
else:
    lines.extend(["","Patient table error","FILE NOT FOUND"])
with open(OUTPUT_FILE,"w") as f:
    f.write("\n".join(lines))
print(f"Audit saved: {OUTPUT_FILE}")
print(f"Tables inspected: {len(TABLES)}")
print(f"Dataset path: {BASE_DIR}")