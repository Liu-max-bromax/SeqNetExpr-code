"""Write URLs, file sizes, and SHA-256 digests for downloaded source files."""

import hashlib
import json
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EBI = "https://ftp.ebi.ac.uk/pub/databases/microarray/data/atlas/experiments"
RICE_PLANTS = "https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-63"
FISH_ENSEMBL = "https://ftp.ensembl.org/pub/release-116"
STRING = "https://stringdb-static.org/download"

SOURCES = {
    "rice": {
        **{f"raw/ebi/E-MTAB-2037-{part}": f"{EBI}/E-MTAB-2037/E-MTAB-2037-{part}"
           for part in ("tpms.tsv", "configuration.xml", "analysis-methods.tsv")},
        "raw/ensembl_plants_63/Oryza_sativa.IRGSP-1.0.63.gff3.gz":
            f"{RICE_PLANTS}/gff3/oryza_sativa/Oryza_sativa.IRGSP-1.0.63.gff3.gz",
        "raw/ensembl_plants_63/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz":
            f"{RICE_PLANTS}/fasta/oryza_sativa/dna/Oryza_sativa.IRGSP-1.0.dna.toplevel.fa.gz",
        "raw/string_v12/39947.protein.links.v12.0.txt.gz":
            f"{STRING}/protein.links.v12.0/39947.protein.links.v12.0.txt.gz",
        "raw/string_v12/39947.protein.aliases.v12.0.txt.gz":
            f"{STRING}/protein.aliases.v12.0/39947.protein.aliases.v12.0.txt.gz",
        "raw/rapdb/RAP-MSU_2022-09-01.txt.gz":
            "https://rapdb.dna.naro.go.jp/download/archive/RAP-MSU_2022-09-01.txt.gz",
        "raw/plantregmap/regulation_merged_Osj.txt":
            "ftp://ftp.cbi.pku.edu.cn/pub/database/PlantRegMap/08-download/Oryza_sativa_Japonica_Group/binding/regulation_merged_Osj.txt",
    },
    "zebrafish": {
        **{f"raw/ebi/E-ERAD-475-{part}": f"{EBI}/E-ERAD-475/E-ERAD-475-{part}"
           for part in ("tpms.tsv", "configuration.xml", "analysis-methods.tsv")},
        "raw/ensembl_116/Danio_rerio.GRCz11.116.gtf.gz":
            f"{FISH_ENSEMBL}/gtf/danio_rerio/Danio_rerio.GRCz11.116.gtf.gz",
        "raw/ensembl_116/Danio_rerio.GRCz11.dna.primary_assembly.fa.gz":
            f"{FISH_ENSEMBL}/fasta/danio_rerio/dna/Danio_rerio.GRCz11.dna.primary_assembly.fa.gz",
        "raw/string_v12/7955.protein.links.v12.0.txt.gz":
            f"{STRING}/protein.links.v12.0/7955.protein.links.v12.0.txt.gz",
        "raw/tflink_v1/TFLink_Danio_rerio_interactions_All_simpleFormat_v1.0.tsv":
            "https://cdn.netbiol.org/tflink/download_files/TFLink_Danio_rerio_interactions_All_simpleFormat_v1.0.tsv",
        "raw/zfin_2026-10-27/ensembl_1_to_1.txt":
            "https://zfin.org/downloads/ensembl_1_to_1.txt",
        "raw/zfin_2026-10-27/gene.txt": "https://zfin.org/downloads/gene.txt",
        "raw/ncbi/gene2ensembl.gz": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2ensembl.gz",
    },
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    for name, sources in SOURCES.items():
        base = ROOT / f"new_{name}"
        records = []
        for relative, url in sources.items():
            path = base / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            records.append({"path": relative, "url": url,
                            "bytes": path.stat().st_size, "sha256": sha256(path),
                            "used_in_current_preparation": relative != "raw/ncbi/gene2ensembl.gz"})
        output = base / "SOURCE_MANIFEST.json"
        output.write_text(json.dumps({"date_utc": date.today().isoformat(),
                                      "files": records}, indent=2) + "\n")
        print(f"{name}: {len(records)} source files; {output}")


if __name__ == "__main__":
    main()
