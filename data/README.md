# Data

```
data/
├── prepare.py                 python -m data.prepare --config C [--steps download,preprocess,tree] [--dry-run]
├── download_xc.py             Xeno-Canto API v3 queries, or the frozen recording list
├── preprocess.py              mp3 -> 5 s / 16 kHz mono wav (loudest window)
├── build_tree.py              BirdTree species list, posterior -> consensus tree
├── species/<dataset>.yaml     species table
├── frozen/paridae_xc_ids.csv  (folder, xc_id) rows: the recordings behind the paper's Dataset 2
├── trees/<dataset>/           consensus tree (+ posterior sample) shipped with the repository
└── clips/<dataset>/<folder>/*.wav   written by process_data.sh (git-ignored)
```

## Species table

```yaml
name: paridae
tree_backbone: Hackett All Species
species:
  - {xc: "Poecile atricapillus", folder: Poecile_atricapillus, tip: Parus_atricapillus, label: "Po. atricapillus"}
```

`xc` is the scientific name sent to Xeno-Canto, `folder` the clip folder under `dataset.clips_dir`, and `tip`
the name of the species in the tree (BirdTree follows an older taxonomy, hence `Poecile` -> `Parus`). Folders
that are missing from the table are matched by their last two words read as `Genus species`.

## Clips

Mono 16 kHz WAV, exactly 5 s. `preprocess.py` keeps the loudest 5 s window of each recording (0.25 s hop),
zero-pads recordings between `download.min_duration` and 5 s, and drops shorter or silent files.

- **Dataset 2 (Paridae)**: `bash process_data.sh configs/paridae.yaml` downloads the 1,515 recordings listed in
  `frozen/paridae_xc_ids.csv` straight from `https://xeno-canto.org/<id>/download`. With
  `download.frozen_ids: null` it instead queries the API (`XC_API_KEY` required) for the best-rated recordings
  of each species: quality A..`min_quality`, at least `min_duration` seconds, songs and calls only.
- **Dataset 1 (Tyrannidae)**: the paper's clips were trimmed by hand in Raven Pro and are not distributed.
  `configs/tyrannidae.yaml` runs the pipeline on clips you place under `data/clips/tyrannidae/<Genus_species>/`,
  or on an uncurated Xeno-Canto download for the same 21 species.

Xeno-Canto recordings carry per-recording Creative Commons licenses; check them before redistributing audio.

## Trees

Trees are read with Biopython (`.nex`/`.nexus` as NEXUS, anything else as Newick); unrooted trees are
midpoint-rooted. Internal nodes are named `Internal001`, `Internal002`, ... in preorder.

- `trees/paridae/paridae.nwk`: consensus of a 1,000-tree BirdTree posterior sample (Hackett All Species
  backbone, `paridae_posterior.nex`): the most frequent topology with median branch lengths, built by
  `build_tree.consensus_from_posterior`.
- `trees/tyrannidae/consensus_tree.nex`: maximum clade credibility tree over 10,000 BirdTree posterior trees
  (Ericson Stage 2 backbone), built with `bird_phylo_trees.R` (see the README in that folder);
  `pruned_10000_trees.nex` holds the pruned posterior.

For a new clade: fill in a species table, run `bash process_data.sh <config> tree` once to get the tip list and
instructions for <https://birdtree.org/subsets/>, save the downloaded NEXUS sample as
`download.tree_posterior`, and run the `tree` step again.
