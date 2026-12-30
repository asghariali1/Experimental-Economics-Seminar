set.seed(42)
library("BVAR")

#get the current script directory - works in both RStudio and command line
script_dir <- tryCatch({
  # Try RStudio API first
  dirname(rstudioapi::getActiveDocumentContext()$path)
}, error = function(e) {
  # When run via Rscript, get from command args
  cmdArgs <- commandArgs(trailingOnly = FALSE)
  fileArg <- cmdArgs[grep("^--file=", cmdArgs)]
  if (length(fileArg) > 0) {
    dirname(sub("^--file=", "", fileArg))
  } else {
    # Fallback to current working directory
    getwd()
  }
})

setwd(file.path(script_dir, ".."))  # project root

# Load data
data <- read.csv("./data/BVAR_dataset_combined_differenced.csv")

log_gdp <- (log(data$GDP))
data$GDP <- c(NA, diff(log_gdp))
data <- data[-1, ] 

# Remove Date and Month columns
data <- data[, !(names(data) %in% c("Year", "Month"))]

# Separate GDP from other variables
gdp <- data$GDP
other_vars <- data[, names(data) != "GDP"]

# Remove highly correlated variables from other_vars only
cor_matrix <- cor(other_vars)
library(caret)
high_cor <- findCorrelation(cor_matrix, cutoff = 0.95)
if(length(high_cor) > 0) {
  other_vars <- other_vars[, -high_cor]
}

# Keep only first 9 other variables to have 10 total (GDP + 9)
#if(ncol(other_vars) > 9) {
# other_vars <- other_vars[, 1:9]
#}

# Standardize other variables
other_vars <- as.data.frame(scale(other_vars))

# Recombine with GDP as first column
data <- cbind(GDP = gdp, other_vars)

#split the data into train and test
#test is the last 11 observations
train_data <- data[1:(nrow(data)-11), ]
test_data <- data[(nrow(data)-10):nrow(data), ]
data <- train_data



mn <- bv_minnesota(
  lambda = bv_lambda(mode = 1.5, sd = 0.4, min = 0.0001, max = 5),
  alpha = bv_alpha(mode = 2), var = 1e07)


soc <- bv_soc(mode = 1, sd = 1, min = 1e-04, max = 50)
sur <- bv_sur(mode = 1, sd = 1, min = 1e-04, max = 50)

priors <- bv_priors(hyper = "auto", mn = mn, soc = soc, sur = sur)

mh <- bv_metropolis(scale_hess = c(0.05, 0.0001, 0.0001),
                    adjust_acc = TRUE, acc_lower = 0.25, acc_upper = 0.45)

 run <- bvar(data, lags = 4, n_draw = 15000, n_burn = 5000, n_thin = 20,
            priors = priors, mh = mh, verbose = TRUE)


print(run)

plot(run)


predict(run) <- predict(run, horizon = 11, conf_bands = c(0.05, 0.16))

pred <- predict(run, horizon = 11, conf_bands = c(0.05, 0.16))


# Save the plot (base graphics, so use a png device rather than ggsave)
plot_path <- "results/plots/BVAR_GDP_forecast.png"
png(plot_path, width = 2400, height = 1400, res = 300)
plot(pred, area = TRUE, t_back = 32,
     vars = c("GDP"))
dev.off()

print(paste("\nGDP annual growth rate plot saved to:", plot_path))

# Extract the GDP predictions correctly
# The predictions are in pred$fcast which is a 3D array: [draws, horizons, variables]
gdp_idx <- which(colnames(data) == "GDP")

# Extract all draws for GDP across all horizons
# pred$fcast has dimensions: [n_draws, n_horizons, n_variables]
gdp_draws <- pred$fcast[, , gdp_idx]  # [n_draws, n_horizons]

#save the draws
write.csv(gdp_draws, "./results/BVAR_draws.csv",row.names=FALSE)

# Get the last actual log GDP value in the training set
last_log_gdp <- (log_gdp[length(log_gdp)-11])
# Get the last actual GDP value
last_gdp <- exp(last_log_gdp)

predicted_gdp <- data.frame(horizon = 1:11, gdp = NA)


for (i in 1:11) {
  #get the first horizon prediction median 
  diff <- median(gdp_draws[, i])
  predicted_gdp$gdp[i] <- exp(last_log_gdp + diff)
  last_log_gdp <- last_log_gdp + diff
}


# Open the existing csv file
existing_forecasts <- read.csv("./results/predictions_unadjusted.csv")

# Add the new forecasts to the existing file (using actual GDP, not log GDP)
existing_forecasts$BVAR_GDP_Forecast <- predicted_gdp$gdp
# Save the updated file
write.csv(existing_forecasts, "./results/predictions_unadjusted.csv", row.names = FALSE)


predicted_logdiff <- data.frame(horizon = 1:11, BVAR_logdiff = NA)


for (i in 1:11) {
  #get the first horizon prediction median 
  diff <- median(gdp_draws[, i])
  predicted_logdiff$BVAR_logdiff[i] <-  diff*100
}


# Also save the log diff forecasts
existing_forecasts_log_diff <- read.csv("./results/logdiff_predictions.csv")
existing_forecasts_log_diff$BVAR_GDP_Forecast <- predicted_logdiff$BVAR_logdiff
# Save the log diff forecasts
write.csv(existing_forecasts_log_diff, "./results/logdiff_predictions.csv", row.names = FALSE)


forecast_percentile <- data.frame(horizon = 1:11 , "5_percent" = NA ,"25_percent"=NA, "Median"= NA,  "75_percent"=NA,"95_percent"=NA)


for (i in 1:11) {
  forecast_percentile$`5_percent`[i] <- quantile(gdp_draws[, i], probs = 0.05)
  forecast_percentile$`25_percent`[i] <- quantile(gdp_draws[, i], probs = 0.25)
  forecast_percentile$Median[i] <- quantile(gdp_draws[, i], probs = 0.5)
  forecast_percentile$`75_percent`[i] <- quantile(gdp_draws[, i], probs = 0.75)
  forecast_percentile$`95_percent`[i] <- quantile(gdp_draws[, i], probs = 0.95)
}

# Convert log diff to gdp 
last_log_gdp <- (log_gdp[length(log_gdp)-11])
last_log_gdp_5percent <- (log_gdp[length(log_gdp)-11])
last_log_gdp_25percent <- (log_gdp[length(log_gdp)-11])
last_log_gdp_50percent <- (log_gdp[length(log_gdp)-11])
last_log_gdp_75percent <- (log_gdp[length(log_gdp)-11])
last_log_gdp_95percent <- (log_gdp[length(log_gdp)-11])
for (i in 1:11) {
  forecast_percentile$`5_percent`[i] <- exp(last_log_gdp_5percent + forecast_percentile$`5_percent`[i])
  forecast_percentile$`25_percent`[i] <- exp(last_log_gdp_25percent + forecast_percentile$`25_percent`[i])
  forecast_percentile$Median[i] <- exp(last_log_gdp + forecast_percentile$Median[i])
  forecast_percentile$`75_percent`[i] <- exp(last_log_gdp_75percent + forecast_percentile$`75_percent`[i])
  forecast_percentile$`95_percent`[i] <- exp(last_log_gdp_95percent + forecast_percentile$`95_percent`[i])
  last_log_gdp_5percent <- log(forecast_percentile$`5_percent`[i])
  last_log_gdp_25percent <- log(forecast_percentile$`25_percent`[i])
  last_log_gdp_75percent <- log(forecast_percentile$`75_percent`[i])
  last_log_gdp_95percent <- log(forecast_percentile$`95_percent`[i])
  last_log_gdp_median <- log(forecast_percentile$Median[i])
}

# Save the log diff forecasts
write.csv(forecast_percentile, "./results/forecast_percentile.csv", row.names = FALSE)

