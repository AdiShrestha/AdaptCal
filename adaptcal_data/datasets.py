"""Constant metadata for the seven MedMNIST+ tasks (copied from the ``medmnist`` 3.0.x ``INFO`` dictionary)."""

from __future__ import annotations

from dataclasses import dataclass, replace

ZENODO_224 = "https://zenodo.org/records/{record}/files/{flag}_224.npz?download=1"


@dataclass(frozen=True)
class Task:
    """One classification task: identifiers, label set, official split sizes and the 224 px input file."""

    task_id: str
    flag: str
    n_channels: int
    n_samples: dict
    license: str
    md5_224: str
    labels: tuple
    record: str = "10519652"
    api_flag: str | None = None

    @property
    def n_classes(self) -> int:
        return len(self.labels)

    @property
    def rgb(self) -> bool:
        return self.n_channels == 3

    @property
    def url_224(self) -> str:
        return ZENODO_224.format(record=self.record, flag=self.flag)

    @property
    def corruption_flag(self) -> str:
        return self.api_flag or self.flag

    @property
    def file_name(self) -> str:
        return f"{self.flag}_224.npz"


TASKS: dict[str, Task] = {
    t.task_id: t
    for t in (
        Task("path", "pathmnist", 3, {"train": 89996, "val": 10004, "test": 7180}, "CC BY 4.0",
             "2c51a510bcdc9cf8ddb2af93af1eadec",
             ("adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle", "normal colon mucosa",
              "cancer-associated stroma", "colorectal adenocarcinoma epithelium")),
        Task("derma", "dermamnist", 3, {"train": 7007, "val": 1003, "test": 2005}, "CC BY-NC 4.0",
             "8974907d8e169bef5f5b96bc506ae45d",
             ("actinic keratoses and intraepithelial carcinoma", "basal cell carcinoma", "benign keratosis-like lesions",
              "dermatofibroma", "melanoma", "melanocytic nevi", "vascular lesions")),
        Task("blood", "bloodmnist", 3, {"train": 11959, "val": 1712, "test": 3421}, "CC BY 4.0",
             "b718ff6835fcbdb22ba9eacccd7b2601",
             ("basophil", "eosinophil", "erythroblast", "immature granulocytes(myelocytes, metamyelocytes and "
              "promyelocytes)", "lymphocyte", "monocyte", "neutrophil", "platelet")),
        Task("retina", "retinamnist", 3, {"train": 1080, "val": 120, "test": 400}, "CC BY 4.0",
             "eae7e3b6f3fcbda4ae613ebdcbe35348", ("0", "1", "2", "3", "4")),
        Task("oct", "octmnist", 1, {"train": 97477, "val": 10832, "test": 1000}, "CC BY 4.0",
             "abc493b6d529d5de7569faaef2773ba3",
             ("choroidal neovascularization", "diabetic macular edema", "drusen", "normal")),
        Task("tissue", "tissuemnist", 1, {"train": 165466, "val": 23640, "test": 47280}, "CC BY 4.0",
             "b077128c4a949f0a4eb01517f9037b9c",
             ("Collecting Duct, Connecting Tubule", "Distal Convoluted Tubule", "Glomerular endothelial cells",
              "Interstitial endothelial cells", "Leukocytes", "Podocytes", "Proximal Tubule Segments",
              "Thick Ascending Limb")),
        Task("organa", "organamnist", 1, {"train": 34561, "val": 6491, "test": 17778}, "CC BY 4.0",
             "50747347e05c87dd3aaf92c49f9f3170",
             ("bladder", "femur-left", "femur-right", "heart", "kidney-left", "kidney-right", "liver", "lung-left",
              "lung-right", "pancreas", "spleen")),
    )
}

ORIGINAL_DERMA = TASKS["derma"]
TASKS["derma"] = replace(ORIGINAL_DERMA, flag="dermamnist_corrected", api_flag="dermamnist", record="12739457",
                         n_samples={"train": 8215, "val": 573, "test": 1227},
                         md5_224="84920fb70c83b234c295b6f0d4ae2bc0")

BY_FLAG = {t.flag: t for t in (*TASKS.values(), ORIGINAL_DERMA)}


def get(name: str) -> Task:
    """Look a task up by task id (``blood``) or MedMNIST flag (``bloodmnist``)."""
    if name in TASKS:
        return TASKS[name]
    if name in BY_FLAG:
        return BY_FLAG[name]
    raise KeyError(f"unknown task {name!r}")
