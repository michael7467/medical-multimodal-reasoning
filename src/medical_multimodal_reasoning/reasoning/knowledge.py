from dataclasses import dataclass


@dataclass(frozen=True)
class Snippet:
    id: str
    label: str
    text: str


KNOWLEDGE = [
    Snippet("K1", "ADI", "Adipose tissue consists of large, empty-looking fat cells with thin membranes and small nuclei pushed to the cell edge."),
    Snippet("K2", "BACK", "Background regions contain no tissue and appear as empty white or uniformly pale areas of the slide."),
    Snippet("K3", "DEB", "Debris consists of necrotic material and cell fragments, with scattered nuclear fragments and no organised tissue architecture."),
    Snippet("K4", "LYM", "Lymphocytes appear as dense sheets of small round cells with dark round nuclei and very little cytoplasm."),
    Snippet("K5", "MUC", "Mucus appears as pale, mostly acellular material with a wispy or stringy texture."),
    Snippet("K6", "MUS", "Smooth muscle shows elongated cells with cigar-shaped nuclei and pink cytoplasm, arranged in parallel bundles."),
    Snippet("K7", "NORM", "Normal colon mucosa shows regular crypts lined by columnar epithelium with goblet cells, arranged in an orderly pattern."),
    Snippet("K8", "STR", "Cancer-associated stroma is connective tissue around a tumour, with spindle-shaped fibroblasts and pink collagen fibres."),
    Snippet("K9", "TUM", "Colorectal adenocarcinoma shows irregular, crowded glands with enlarged, dark nuclei and loss of normal crypt architecture."),
]
