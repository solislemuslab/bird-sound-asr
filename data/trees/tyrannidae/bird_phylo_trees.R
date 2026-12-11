# =============================================================================
# Phylogenetic Bird Trees

# Description: Download, prune, and visualize Ericson Stage 2 bird phylogenies
# from the VertLife/BirdTree database (Jetz et al. 2012) for 21 Tyrannidae 
# species used in the Bird CNN project.

# Source: https://birdtree.org/downloads/
# =============================================================================

# Load Packages -----------------------------------------------------------

library(dplyr)          # Data manipulation
library(data.table)     # Fast data handling
library(ggplot2)        # Plotting
library(vegan)          # Community ecology analyses
library(ape)            # Reading and manipulating phylogenies
library(phangorn)       # Maximum clade credibility tree
library(phytools)       # Phylogenetic comparative tools

# Setup Directory ---------------------------------------------------------

setwd('C:/Users/santi/Documents/SoundForestLab/Bird CNN project Claudia/Bird Phylogenetic Trees')

# Unzip Ericson Stage 2 Tree Files ----------------------------------------
# Each zip contains 1,000 posterior trees from the Ericson backbone (Ericson et al. 2006)
# 10 files x 1,000 trees = 10,000 trees total

zip_files <- list.files(pattern = "EricsonStage2.*\\.zip")
zip_files  # Verify all 10 zip files are present

for (z in zip_files) {
  unzip(z, exdir = "ericson_unzipped")
}

# Locate .tre Files -------------------------------------------------------
# Files are nested inside the zip folder structure

list.files("ericson_unzipped", recursive = TRUE)

tre_files <- list.files("ericson_unzipped", pattern = "\\.tre$", 
                        full.names = TRUE, recursive = TRUE)

# Define Focal Species ----------------------------------------------------
# 21 Tyrannidae (flycatcher) species for the Bird CNN project

my_species <- c(
  "Empidonax_difficilis",
  "Empidonax_flaviventris",
  "Contopus_sordidulus",
  "Empidonax_traillii",
  "Tyrannus_forficatus",
  "Sayornis_saya",
  "Contopus_virens",
  "Empidonax_wrightii",
  "Empidonax_hammondii",
  "Empidonax_fulvifrons",
  "Tyrannus_couchii",
  "Tyrannus_vociferans",
  "Contopus_pertinax",
  "Myiarchus_sagrae",
  "Empidonax_minimus",
  "Myiarchus_tuberculifer",
  "Sayornis_phoebe",
  "Myiodynastes_luteiventris",
  "Sayornis_nigricans",
  "Empidonax_alnorum",
  "Empidonax_virescens"
)

# Verify Species Are Present in the Tree ----------------------------------
# Check that all focal species match the BirdTree taxonomy before pruning

test <- read.tree(tre_files[1])
missing <- my_species[!my_species %in% test[[1]]$tip.label]
missing # Should return character(0) if all species are found

# Prune All 10,000 Trees to Focal Species --------------------------------
# Read each batch of 1,000 trees, prune to focal species, and free memory
# Using read.tree() instead of read.nexus() to avoid parsing errors

pruned_all <- list()
for (f in tre_files) {
  cat("Reading:", basename(f), "\n")
  batch <- read.tree(f)
  pruned_all <- c(pruned_all, lapply(batch, function(t) {
    drop.tip(t, setdiff(t$tip.label, my_species))
  }))
  rm(batch); gc() # Remove batch and free memory
}

class(pruned_all) <- "multiPhylo"

# Optional: Verify Species in Pruned Trees --------------------------------

for (i in 1:min(3, length(tre_files))) {
  cat("\nChecking file:", basename(tre_files[i]), "\n")
  batch <- read.tree(tre_files[i])
  
  # Check first tree in each batch
  tree <- batch[[1]]
  missing <- my_species[!my_species %in% tree$tip.label]
  
  if(length(missing) == 0) {
    cat("✓ All species present in this tree\n")
  } else {
    cat("✗ Missing:", paste(missing, collapse = ", "), "\n")
  }
}

# Build Consensus Tree ----------------------------------------------------
# Maximum clade credibility (MCC) tree: selects the tree from the posterior 
# with the highest product of clade support values. Retains original branch lengths.

consensus_tree <- maxCladeCred(pruned_all)

# Save Outputs ------------------------------------------------------------

# Full posterior: 10,000 pruned trees
write.nexus(pruned_all, file = "pruned_10000_trees.nex")
# Consensus tree: single MCC tree
write.nexus(consensus_tree, file = "consensus_tree.nex")

# Plot Consensus Tree -----------------------------------------------------

library(ggtree) # extends ggplot2 for visualizating and annotating phylogenetic trees 

#Define genus-level color scheme

genus_colors <- c(
  Empidonax = "#E63946",
  Contopus = "#457B9D",
  Tyrannus = "#2A9D8F",
  Sayornis = "#E9C46A",
  Myiarchus = "#F4A261",
  Myiodynastes = "#264653"
)

# Create dataframe mapping tips to genera for coloring

tip_genus <- sapply(strsplit(consensus_tree$tip.label, "_"), `[`, 1)
tree_data <- data.frame(
  label = consensus_tree$tip.label,
  genus = tip_genus
)

# Build tree plot with genus-colored tip labels and clade support values

p <- ggtree(consensus_tree, size = 1) %<+% tree_data +
  geom_tiplab(aes(color = genus),
              fontface = "italic",       # Italicize species names (taxonomic convention)
              size = 5,
              offset = 0.5) +
  geom_nodelab(aes(label = ifelse(!is.na(as.numeric(label)) & as.numeric(label) > 0.9, 
                                  round(as.numeric(label), 2), "")),
               size = 2.5,
               color = "black",
               hjust = 1.2, vjust = -0.5) +  # Show clade support > 0.9
  scale_color_manual(values = genus_colors, name = "Genus") +
  theme_tree2() +
  xlim(0, max(nodeHeights(consensus_tree)) * 1.3) +  # Extra space for tip labels
  theme(
    legend.position = "right",
    legend.title = element_text(face = "bold"),
    legend.text = element_text(face = "italic", size = 10)
  )

p

# Save Plot ---------------------------------------------------------------

ggsave("consensus_tree_plot.png", p, width = 10, height = 8, dpi = 600)

p <- ggtree(consensus_tree, size = 1) %<+% tree_data +
  geom_tiplab(aes(color = genus),
              fontface = "italic",
              size = 5,
              offset = 0.5) +
  geom_nodelab(aes(label = ifelse(!is.na(as.numeric(label)) & as.numeric(label) > 0.9, 
                                  round(as.numeric(label), 2), "")),
               size = 2.5,
               color = "black",
               hjust = 1.2, vjust = -0.5) +
  scale_color_manual(values = genus_colors, name = "Genus") +
  theme_tree2() +
  xlim(0, max(nodeHeights(consensus_tree)) * 1.3) +
  theme(
    legend.position = "right",
    legend.title = element_text(face = "bold"),
    legend.text = element_text(face = "italic", size = 10)
  )

p
ggsave("consensus_tree_plot.png", p, width = 10, height = 8, dpi = 600)
