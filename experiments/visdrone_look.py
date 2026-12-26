from ultralytics.data.utils import check_det_dataset

data = check_det_dataset("VisDrone.yaml")
print(data["names"])
print(data["train"])