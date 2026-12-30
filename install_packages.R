# Installs the R packages used by the scripts in code/
repos <- "https://cloud.r-project.org"
pkgs <- c("BVAR", "caret", "readr", "dplyr", "devtools", "remotes")
missing <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) install.packages(missing, repos = repos)

# MacroRF is not on CRAN; install it from the author's repository
if (!requireNamespace("MacroRF", quietly = TRUE)) {
  remotes::install_github("philgoucou/macrorf")
}
