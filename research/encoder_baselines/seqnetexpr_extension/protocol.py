"""Datasets and controls for the SeqNetExpr backbone extension."""

from dataclasses import dataclass
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ENCODERS = HERE.parent
ALL = ENCODERS.parent
JOURNAL = ALL / "journal_materials"
SEEDS = (42, 456, 1024)
MODELS = {
    "caduceus_ph": ("caduceus-ph_seqlen-131k_d_model-256_n_layer-16", 256),
    "plantgfm": ("plantgfm-pretrained", 1024),
}
DEFINE_MAIN = ("sequence_only", "hgnt", "graph_no_edges", "randomized_graph")
ABLATIONS = ("ppi_only", "tf_only", "unified_graph")
DUAL_GRID = ("gatv2_qv", "gatv22_qv", "gcn_qv", "gcn2_qv", "sage_qv",
             "sage2_qv", "gcn2_concat", "gcn2_softmax")
SINGLE_GRID = ("gatv2_qv", "gatv22_qv", "gcn_qv", "gcn2_qv", "sage_qv",
               "sage2_qv", "gcn2_concat", "gcn2_add")
GRAPH_OPERATORS = ("gcn", "gcn2", "gatv2", "gatv22", "sage", "sage2")
HUMAN_MOUSE_FUSIONS = ("global_weighted", "qkv_separate", "qkv_graph_mean",
                       "scalar_gate", "feature_gate", "relation_gate", "concat_mlp")
PLANT_SUPPLEMENT_GRID = ("gatv22_qv", "gcn_qv", "gcn2_qv",
                         "gcn2_concat", "gcn3_qv", "gcn_gate")
EXTERNAL_PLANT_CONTROL_HEAD = {"zea": "gatv22_qv", "sor": "gatv22_qv",
                               "sol": "gcn2_qv", "ara": "gcn_qv"}


@dataclass(frozen=True)
class Task:
    species: str
    cohort: str
    tissue: str = "expression"

    @property
    def key(self):
        if self.tissue == "expression":
            return f"{self.species}_{self.cohort}"
        return f"{self.species}_{self.tissue}_{self.cohort}"

    @property
    def plant(self):
        return self.tissue != "expression"

    @property
    def plant_source(self):
        if self.plant and self.cohort == "a" and self.species != "rice":
            return "original"
        return "external"

    @property
    def graph_variant(self):
        return "gcn2_qv" if self.species in ("rice", "zebrafish") else "gatv2_qv"

    def modes(self):
        return DEFINE_MAIN if self.species == "crayfish" else DEFINE_MAIN + ABLATIONS

    def grid(self):
        names = SINGLE_GRID if self.species == "crayfish" else DUAL_GRID
        return tuple(name for name in names if name != self.graph_variant)


def paper_graph_choices(task):
    """Network controls and matched architecture grids in the November 10 tables."""
    control_head = task.graph_variant
    if task.species == "crayfish" and task.cohort == "a":
        control_head = "gcn2_qv"
    if task.plant_source == "external":
        control_head = EXTERNAL_PLANT_CONTROL_HEAD.get(task.species, control_head)
    if control_head != task.graph_variant:
        yield control_head, control_head
        yield "randomized_graph", control_head
    yield "graph_no_edges", control_head
    if task.species != "crayfish":
        yield "ppi_only", control_head
        yield "tf_only", control_head

    if task.species in ("human", "mouse") and task.cohort == "a":
        grid = (f"{op}__{fusion}" for op in ("gcn1", "gcn2", "gatv2_1", "gatv2_2")
                for fusion in HUMAN_MOUSE_FUSIONS)
    elif task.species == "crayfish" and task.cohort == "a":
        grid = (f"{op}_{fusion}" for op in GRAPH_OPERATORS for fusion in ("qv", "concat", "add"))
    elif task.species == "zebrafish":
        grid = (f"{op}_{fusion}" for op in GRAPH_OPERATORS for fusion in ("qv", "concat", "softmax"))
    elif task.species in EXTERNAL_PLANT_CONTROL_HEAD and task.cohort == "b":
        grid = PLANT_SUPPLEMENT_GRID
    else:
        grid = ()
    for architecture in dict.fromkeys(grid):
        if architecture not in (task.graph_variant, control_head):
            yield architecture, architecture


TASKS = {task.key: task for task in (
    *(Task(species, cohort) for species in ("human", "mouse", "crayfish", "zebrafish")
      for cohort in ("a", "b")),
    *(Task(species, cohort, tissue) for species in ("zea", "sol", "ara", "sor")
      for tissue in ("leaf", "root") for cohort in ("a", "b")),
    *(Task("rice", "a", tissue) for tissue in ("leaf", "root")),
)}


def pairs(models, tasks, both_kingdoms):
    for model in models:
        for task in tasks:
            if both_kingdoms or (model == "plantgfm") == task.plant:
                yield model, task


def uses_original_merged_head(task):
    return task.species not in ("crayfish", "rice", "zebrafish")


def matches_protocol(record):
    if record["condition"] != "unified_graph" or not uses_original_merged_head(TASKS[record["task"]]):
        return True
    return record.get("graph_implementation") == "original_single_relation"


def add_project_imports():
    for directory in (ENCODERS, JOURNAL, ALL / "new_rice", ALL / "new_zebrafish", ALL / "new_plant"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
