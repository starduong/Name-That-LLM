from src.models.baseline import MajorityModel, RandomModel
from src.models.embed import EmbedLR
from src.models.hf_classifier import DebertaClassifier, LoraClassifier
from src.models.hierarchical import HierarchicalModel
from src.models.lgbm import StyleModel
from src.models.linear import NBSVM, CharLR, WordSVC

MODEL_CLASSES = {
    "random": RandomModel,
    "majority": MajorityModel,
    "style": StyleModel,
    "char_lr": CharLR,
    "word_svc": WordSVC,
    "nbsvm": NBSVM,
    "embed": EmbedLR,
    "deberta": DebertaClassifier,
    "lora": LoraClassifier,
    "hierarchical": HierarchicalModel,
}


def build_model(cfg: dict):
    cls = MODEL_CLASSES[cfg["class"]]
    return cls(text_transform=cfg.get("text_transform"), first_n_words=cfg.get("first_n_words"),
               **cfg.get("params", {}))
