#!/usr/bin/env Rscript
# ============================================================================
# Test statistici per il confronto di più tecniche (libreria scmamp)
#
# Metodologia (Calvo & Santafé, R Journal 2016; raccomandazioni per <= 5 algoritmi):
#   1. Test omnibus: Friedman aligned ranks e Quade
#   2. Se l'omnibus è significativo: confronti a coppie (tutti contro tutti)
#      con correzione di Bergmann & Hommel
#   3. Grafico a differenza critica (Nemenyi) come riferimento visivo
#
# Uso:
#   Rscript statistical_tests.R [cartella_csv] [cartella_output]
# Default: "metriche_per_tecnica" accanto allo script, e
#          "risultati_test_<nome cartella csv>" accanto allo script.
# ============================================================================

# ----------------------------------------------------------------------------
# CONFIGURAZIONE
# ----------------------------------------------------------------------------
ALPHA <- 0.05
MAX_NA_FRACTION <- 0.2   # una tecnica con più del 20% di NaN viene esclusa dal confronto

# Direzione di ogni metrica (TRUE = più alto è meglio)
HIGHER_IS_BETTER <- c(accuracy = TRUE, loss = FALSE, flops = FALSE, banda = FALSE, energia = FALSE)

# ----------------------------------------------------------------------------
# PERCORSI
# ----------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
script_dir <- local({
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f)) dirname(normalizePath(f[1])) else getwd()
})
input_dir <- if (length(args) >= 1) args[1] else file.path(script_dir, "metriche_per_tecnica")
if (!dir.exists(input_dir)) stop("Cartella dei CSV non trovata: ", input_dir)
input_dir <- normalizePath(input_dir)
out_dir <- if (length(args) >= 2) args[2] else
  file.path(script_dir, paste0("risultati_test_", basename(input_dir)))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# ----------------------------------------------------------------------------
# INSTALLAZIONE / CARICAMENTO DI scmamp
# I pacchetti vengono installati in una libreria PERSONALE (non serve sudo).
# ----------------------------------------------------------------------------
user_lib <- Sys.getenv("R_LIBS_USER")
if (!nzchar(user_lib)) user_lib <- file.path(Sys.getenv("HOME"), "R", "library")
dir.create(user_lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(user_lib, .libPaths()))   # da qui install.packages() usa user_lib come destinazione

repos <- "https://cloud.r-project.org"
try_install <- function(label, expr) {
  message(label)
  tryCatch(expr, error = function(e) message("  errore: ", conditionMessage(e)))
}

if (!requireNamespace("scmamp", quietly = TRUE)) {
  try_install("Pacchetto scmamp non trovato: provo da CRAN...",
              install.packages("scmamp", repos = repos))
}
if (!requireNamespace("scmamp", quietly = TRUE)) {
  if (!requireNamespace("remotes", quietly = TRUE))
    try_install("Installo 'remotes'...", install.packages("remotes", repos = repos))
  try_install("Provo da GitHub (b0rxa/scmamp)...",
              remotes::install_github("b0rxa/scmamp", upgrade = "never"))
}
if (!requireNamespace("scmamp", quietly = TRUE)) {
  stop("Impossibile installare scmamp. Leggi gli errori sopra: di solito mancano pacchetti di sistema.\n",
       "Su Ubuntu/WSL prova: sudo apt install r-cran-ggplot2 r-cran-reshape2 r-cran-remotes\n",
       "e rilancia lo script.", call. = FALSE)
}
suppressPackageStartupMessages({
  library(scmamp)
  library(ggplot2)
})

sink(file.path(out_dir, "report.txt"), split = TRUE)  # tutto l'output a video va anche in report.txt
cat("Cartella CSV:    ", input_dir, "\n", "Cartella output: ", out_dir, "\n", "alpha = ", ALPHA, "\n", sep = "")

# ----------------------------------------------------------------------------
# FUNZIONI DI SUPPORTO
# ----------------------------------------------------------------------------
load_metric <- function(path) {
  df <- read.csv(path, na.strings = c("NA", "nan", "NaN", ""), check.names = FALSE)
  df$experiment_id <- NULL
  df[] <- lapply(df, as.numeric)
  df
}

# Esclude le tecniche con troppi NaN e poi le ripetizioni che hanno ancora NaN
clean_data <- function(df) {
  na_frac <- colMeans(is.na(df))
  dropped <- names(na_frac)[na_frac > MAX_NA_FRACTION]
  for (d in dropped)
    cat(sprintf("  [ATTENZIONE] '%s' esclusa: %d NaN su %d ripetizioni\n", d, sum(is.na(df[[d]])), nrow(df)))
  df <- df[, na_frac <= MAX_NA_FRACTION, drop = FALSE]
  n_before <- nrow(df)
  df <- df[complete.cases(df), , drop = FALSE]
  if (nrow(df) < n_before) cat(sprintf("  [ATTENZIONE] scartate %d ripetizioni con NaN\n", n_before - nrow(df)))
  df
}

describe <- function(df) {
  data.frame(technique = names(df), n = nrow(df),
             mean = sapply(df, mean), sd = sapply(df, sd), median = sapply(df, median),
             min = sapply(df, min), max = sapply(df, max), row.names = NULL)
}

summary_rows <- list()
add_row <- function(metric, test, res, data) {
  summary_rows[[length(summary_rows) + 1]] <<- data.frame(
    metric = metric, test = test, n_blocks = nrow(data), n_algorithms = ncol(data),
    statistic = unname(res$statistic), p_value = res$p.value, significant = res$p.value < ALPHA)
}

# ----------------------------------------------------------------------------
# ANALISI DI UNA METRICA
# ----------------------------------------------------------------------------
analyze_metric <- function(metric) {
  path <- file.path(input_dir, paste0(metric, ".csv"))
  if (!file.exists(path)) { cat(sprintf("\n[%s] file non trovato, salto.\n", metric)); return(invisible()) }

  cat(sprintf("\n==================== %s ====================\n", toupper(metric)))
  df <- clean_data(load_metric(path))

  if (ncol(df) < 3 || nrow(df) < 3) {
    cat("  Servono almeno 3 tecniche e 3 ripetizioni validi: salto i test.\n"); print(describe(df)); return(invisible())
  }

  # Metrica deterministica: ogni tecnica ha sempre lo stesso valore -> un test di rango darebbe
  # un p-value estremo solo perché l'ordine è identico in ogni riga, senza alcun significato.
  if (all(sapply(df, function(x) sd(x) == 0))) {
    cat("  Metrica deterministica (nessuna variabilità tra ripetizioni): test non applicabile.\n")
    cat("  Valori costanti per tecnica:\n"); print(unlist(df[1, ]))
    return(invisible())
  }

  desc <- describe(df)
  cat("\n  Statistiche descrittive (valori originali):\n"); print(desc, digits = 4)
  write.csv(desc, file.path(out_dir, paste0("descriptive_", metric, ".csv")), row.names = FALSE)

  # I test lavorano su valori "più alto = meglio": per le metriche da minimizzare si cambia il segno
  data <- if (HIGHER_IS_BETTER[[metric]]) df else -df

  # --- 1. Test omnibus -----------------------------------------------------
  omnibus <- list("Friedman aligned ranks" = friedmanAlignedRanksTest(data),
                  "Quade" = quadeTest(data))
  cat("\n  Test omnibus:\n")
  for (nm in names(omnibus)) {
    cat(sprintf("    %-24s statistica = %.4f | p-value = %s\n", nm,
                unname(omnibus[[nm]]$statistic), format.pval(omnibus[[nm]]$p.value, digits = 3)))
    add_row(metric, nm, omnibus[[nm]], data)
  }

  # --- 2. Post-hoc: tutti contro tutti, Bergmann & Hommel -------------------
  posthoc_tests <- c("Friedman aligned ranks" = "aligned ranks", "Quade" = "quade")
  for (nm in names(omnibus)) {
    if (omnibus[[nm]]$p.value >= ALPHA) {
      cat(sprintf("\n  Omnibus %s non significativo: nessun post-hoc.\n", nm)); next
    }
    cat(sprintf("\n  Post-hoc dopo %s (correzione Bergmann & Hommel), p-value corretti:\n", nm))
    post <- postHocTest(data = data, test = posthoc_tests[[nm]], correct = "bergmann")
    print(post$corrected.pval, digits = 3)
    tag <- gsub(" ", "_", tolower(posthoc_tests[[nm]]))
    write.csv(post$corrected.pval, file.path(out_dir, sprintf("posthoc_%s_%s.csv", metric, tag)))

    tryCatch({
      plt <- plotPvalues(post$corrected.pval, alg.order = order(colMeans(data), decreasing = TRUE))
      ggsave(file.path(out_dir, sprintf("pvalues_%s_%s.png", metric, tag)), plt, width = 7, height = 5)
    }, error = function(e) cat("  [ATTENZIONE] grafico dei p-value non generato: ", conditionMessage(e), "\n"))
  }

  # --- 3. Grafico a differenza critica (Nemenyi, conservativo: solo riferimento visivo) ---
  tryCatch({
    png(file.path(out_dir, sprintf("cd_plot_%s.png", metric)), width = 900, height = 450)
    plotCD(results.matrix = data, alpha = ALPHA)
    dev.off()
  }, error = function(e) {
    if (dev.cur() > 1) dev.off()
    cat("  [ATTENZIONE] grafico CD non generato: ", conditionMessage(e), "\n")
  })
}

# ----------------------------------------------------------------------------
# ESECUZIONE
# ----------------------------------------------------------------------------
for (metric in names(HIGHER_IS_BETTER)) {
  tryCatch(analyze_metric(metric),
           error = function(e) cat(sprintf("\n[ERRORE] metrica '%s': %s\n", metric, conditionMessage(e))))
}

if (length(summary_rows) > 0) {
  omnibus_table <- do.call(rbind, summary_rows)
  write.csv(omnibus_table, file.path(out_dir, "omnibus_summary.csv"), row.names = FALSE)
  cat("\n==================== RIEPILOGO OMNIBUS ====================\n")
  print(omnibus_table, row.names = FALSE, digits = 4)
}
cat("\nFile scritti in:", out_dir, "\n")
sink()