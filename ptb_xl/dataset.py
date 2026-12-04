"""PTB-XL five-class dataset, preserving the original label and split rules."""
from ast import literal_eval
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from .preprocessing import preprocess_ecg, augment_ecg

CLASS_NAMES = ['NORM', 'MI', 'CD', 'HYP', 'STTC']

def get_multiclass_label(scp_dict):
    """
    多分类标签映射：
    0: NORM - 正常
    1: MI - 心肌梗死
    2: CD - 传导障碍
    3: HYP - 肥大
    4: STTC - ST/T波改变
    """
    # 获取置信度最高的标签
    if not scp_dict:
        return -1

    dominant_label = max(scp_dict.items(), key=lambda item: item[1])[0]

    # 正常
    if dominant_label in ['NORM']:
        return 0

    # 心肌梗死 (Myocardial Infarction)
    elif dominant_label in ['IMI','ASMI','ILMI','ALMI','INJAS','LMI','INJAL','IPLMI','IPMI','INJIN','INJLA','PMI','AMI','INJIL','MI']:
        return 1

    # 传导障碍 (Conduction Disturbance)
    elif dominant_label in ['RBBB', 'LBBB', 'CRBBB', 'CLBBB', 'LAFB', '1AVB','2AVB','3AVB','IRBBB','IVCD','LPFB','WPW','ILBBB']:
        return 2

    # 肥大 (Hypertrophy)
    elif dominant_label in ['LVH', 'RVH','LAO/LAE','RAO/RAE','SEHYP']:
        return 3

    # ST/T波改变 (ST/T Change)
    elif dominant_label in ['STTC','NDT','NST_','DIG','LNGQT','ISC_','ISCAL','ISCIN','ISCIL','ISCLA','ISCAS','ANEUR','EL','ISCAN']:
        return 4

    # 其他类别（可根据需要继续添加）
    else:
        return -1


def load_metadata(data_root):
    metadata = pd.read_csv(Path(data_root) / 'ptbxl_database.csv', index_col='ecg_id')
    metadata['scp_codes'] = metadata['scp_codes'].apply(literal_eval)
    metadata['multiclass_label'] = metadata['scp_codes'].apply(get_multiclass_label)
    return metadata.loc[metadata['multiclass_label'] != -1].copy()


def split_by_patient(metadata, seed=42):
    patient_ids = metadata['patient_id'].unique()
    train, test = train_test_split(patient_ids, test_size=0.2, random_state=seed)
    train, val = train_test_split(train, test_size=0.25, random_state=seed)
    return tuple(metadata.loc[metadata['patient_id'].isin(ids)].copy()
                 for ids in (train, val, test))


class PTBXLDataset(Dataset):
    def __init__(self, data_root, metadata, augment=False):
        self.data_root = Path(data_root)
        self.metadata = metadata
        self.augment = augment

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        import wfdb
        row = self.metadata.iloc[idx]
        record = wfdb.rdrecord(str(self.data_root / row['filename_hr']))
        ecg = record.p_signal.T
        if record.fs != 500 or ecg.shape != (12, 5000):
            raise ValueError(f'Unexpected ECG shape or sampling rate: {ecg.shape}, {record.fs}')
        ecg = preprocess_ecg(ecg, sampling_rate=500)
        if self.augment:
            ecg = augment_ecg(ecg)
        return torch.tensor(ecg, dtype=torch.float32), torch.tensor(int(row['multiclass_label']), dtype=torch.long)


def build_datasets(data_root, seed=42):
    train, val, test = split_by_patient(load_metadata(data_root), seed)
    return (PTBXLDataset(data_root, train, augment=True),
            PTBXLDataset(data_root, val), PTBXLDataset(data_root, test))
