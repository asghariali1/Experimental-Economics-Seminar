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

data$GDP <- log(data$GDP)
data$GDP <- c(NA, diff(data$GDP))
data <- data[-1, ] 

# Drop everything after 2020, so that the last 4 rows are 2020 Q1-Q4 (test)
# and the training sample ends in 2019 Q4
data <- data[data$Year <= 2020, ]
n_train <- nrow(data) - 4
stopifnot(all(data$Year[(n_train + 1):nrow(data)] == 2020))


# Remove Date and Month columns
data <- data[, !(names(data) %in% c("Year", "Month"))]


# Separate GDP from other variables
gdp <- data$GDP
other_vars <- data[, names(data) != "GDP"]

# Remove highly correlated variables from other_vars only
cor_matrix <- cor(other_vars[1:n_train, ])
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
# (mean and sd from the training quarters only)
train_mean <- colMeans(other_vars[1:n_train, ])
train_sd <- apply(other_vars[1:n_train, ], 2, sd)
other_vars <- as.data.frame(scale(other_vars, center = train_mean, scale = train_sd))

# Recombine with GDP as first column
data <- cbind(GDP = gdp, other_vars)

#split the data into train and test
#test is the last 11 observations
train_data <- data[1:(nrow(data)-4), ]
test_data <- data[(nrow(data)-3):nrow(data), ]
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



predict(run) <- predict(run, horizon = 4, conf_bands = c(0.05, 0.16))

pred <- predict(run, horizon = 4, conf_bands = c(0.05, 0.16))


# Save the plot (base graphics, so use a png device rather than ggsave)
plot_path <- "results/plots/BVAR_GDP_forecast_COVID.png"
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
write.csv(gdp_draws, "./results/BVAR_draws_COVID.csv",row.names=FALSE)


# Get the last actual GDP value
last_gdp = 904760
last_log_gdp = log(last_gdp)

predicted_gdp <- data.frame(horizon = 1:4, gdp = NA)


for (i in 1:4) {
  #get the first horizon prediction median 
  diff <- median(gdp_draws[, i])
  predicted_gdp$gdp[i] <- exp(last_log_gdp + diff)
  last_log_gdp <- last_log_gdp + diff
}


# Open the existing COVID predictions csv file
existing_forecasts <- read.csv("./results/predictions_unadjusted_COVID.csv")

# Keep only the forecast horizons (4 rows) to match predictions
existing_forecasts <- existing_forecasts[1:4, ]

# Add the new forecasts to the existing file (using actual GDP, not log GDP)
existing_forecasts$BVAR_GDP_Forecast <- predicted_gdp$gdp
# Save the updated file
write.csv(existing_forecasts, "./results/predictions_unadjusted_COVID.csv", row.names = FALSE)


predicted_logdiff <- data.frame(horizon = 1:4 ,BVAR_logdiff = NA)


for (i in 1:4) {
  #get the first horizon prediction median 
  diff <- median(gdp_draws[, i])
  predicted_logdiff$BVAR_logdiff[i] <-  diff*100
}


# Also save the log diff forecasts
existing_forecasts_log_diff <- read.csv("./results/logdiff_predictions_COVID.csv")

# Keep only the forecast horizons (4 rows) to match predictions
existing_forecasts_log_diff <- existing_forecasts_log_diff[1:4, ]

existing_forecasts_log_diff$BVAR_GDP_Forecast <- predicted_logdiff$BVAR_logdiff
# Save the log diff forecasts
write.csv(existing_forecasts_log_diff, "./results/logdiff_predictions_COVID.csv", row.names = FALSE)

