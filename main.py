import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from src.classes import StandardScalerVAR
from src.functions import generate_x_lag_cur_var, progress_bar

# Define training parameters
n_simulations = 30
p_max = 4
cv_splits = 3
poly_degree_max = 2
knn_k_max = 6

# Fraction of simulated forecasts used to calculate prediction intervals
prediction_interval = 0.95
alpha = 1 - prediction_interval

# List of non-linear models to explore
model_types = ["poly", "knn"]

# Define our GridSearchCV parameters.
# We skip degree = 1 to save on compute time and to avoid repeating a purely linear model.
param_grid_poly = dict(polynomialfeatures__degree=[i for i in range(2, poly_degree_max + 1)])

# We skip k=1 and weights="distance" to save on compute time and to avoid overfitting.
param_grid_knn = dict(kneighborsregressor__n_neighbors=[i for i in range(2, knn_k_max + 1)],
                      kneighborsregressor__weights=["uniform"])

# Create a random number generator
rng = np.random.default_rng(0)

# Import information describing the initial conditions of each batch
df_ic = pd.read_csv(os.path.join("datasets", "initial_conditions.csv"))

# Extract the unique batch IDs
train_batch_ids = [1,10,19,64,73,82,127,136,145,442,451,460,505,514,523,568,577,586,883,892,901,946,955,964,1009,1018,1027]
test_batch_ids = [2,515,1028]

#imports seperate batch .csv files into one df
dfs = []

for batch_id in train_batch_ids + test_batch_ids:
    df_batch = pd.read_csv(os.path.join("datasets", f"batch_{batch_id:04d}.csv"))
    df_batch["Batch ID"] = batch_id
    df_batch.insert(0, "Batch ID", df_batch.pop("Batch ID"))
    dfs.append(df_batch)

df = pd.concat(dfs, ignore_index=True)

# Select all process variables to include in the NVAR model
features = df.columns[2:]

# Select the variable that will be plotted and evaluated
feature_plot = "mAb [mg/L]"
idx_fp = np.argmax(features == feature_plot)

# Extract units for plotting and reporting
units = feature_plot.split(" [")[-1][:-1]

# These will be used to organize the subplots according to the experimental initial conditions
ic_glucose = np.array([5.0, 20.0, 35.0])
ic_glutamine = np.array([1.0, 4.0, 7.0])
ic_vcd = np.array([200000.0, 800000.0, 1400000.0])

nrows = len(ic_glucose)
ncols = len(ic_glutamine)

n_iters = len(model_types) * p_max * len(train_batch_ids) * n_simulations
c_iter = 0
records = []

do_training = False
if do_training:
    for model_type in model_types:
        # Evaluate NVAR models with different numbers of lagged values
        for p in range(1, p_max + 1):
            # Create figures containing one subplot for each set glutamine-glucose combinations. One figure per vcd condition is made.
            rmse_forecasts = []
            for vcd_level in ic_vcd:
                fig, axes = plt.subplots(nrows,ncols,figsize=((29.21 / 2.54), (12.09 / 2.54)),dpi=300,layout="constrained")

                y_min = 0
                y_max = np.max(df.loc[:, feature_plot])

                # Leave-one-batch-out cross-validation
                for batch_id_test in train_batch_ids:

                    #Sets the initial condition for this set of data
                    idx_ic = (df_ic["Batch ID"] == batch_id_test).idxmax()

                    # Training batches contain all batches except the test batch
                    batch_train_ids = np.array([i for i in train_batch_ids if i != batch_id_test])

                    # Generate the lagged value dataset used to train NVAR(p)
                    x_lag_train, x_cur_train, _, b_cur_train = generate_x_lag_cur_var(p=p, batch_ids=batch_train_ids, df=df,
                                                                                      features=features)

                    a_min = np.min(x_cur_train, axis=0)
                    a_max = np.max(x_cur_train, axis=0)

                    # Create the model
                    if model_type == "poly":
                        model = make_pipeline(
                            StandardScalerVAR(p=p),
                            PolynomialFeatures(include_bias=False),
                            LinearRegression()
                        )
                        param_grid = param_grid_poly
                    elif model_type == "knn":
                        model = make_pipeline(
                            StandardScalerVAR(p=p),
                            KNeighborsRegressor()
                        )
                        param_grid = param_grid_knn
                    else:
                        model = None
                        param_grid = {}

                    # Keep the batches separate in GridSearchCV
                    gkf = GroupKFold(n_splits=cv_splits)
                    model_gscv = GridSearchCV(model, param_grid=param_grid, cv=gkf, scoring="neg_root_mean_squared_error",
                                              return_train_score=True)

                    # Fit the model
                    model_gscv.fit(x_lag_train, x_cur_train, groups=b_cur_train)

                    # Calculate residual errors on the training data.
                    # These residuals will later be sampled during forecast simulations to estimate white noise.
                    x_cur_train_pred = model_gscv.predict(x_lag_train)
                    x_cur_train_res = x_cur_train_pred - x_cur_train

                    # Initial state containing all process variables
                    mask = df["Batch ID"] == batch_id_test
                    x_test = df.loc[mask, features].to_numpy()
                    x_initial = x_test[0]

                    # Determine which subplot corresponds to the test batch initial conditions
                    initial_glucose = df_ic.at[idx_ic, "Glucose [mM]"]
                    initial_glutamine = df_ic.at[idx_ic, "Glutamine [mM]"]
                    initial_vcd = df_ic.at[idx_ic, "VCD [cells/mL]"]

                    # Skip batches not belonging to this VCD figure
                    if initial_vcd != vcd_level:
                        continue

                    i_ax = np.argmax(ic_glucose == initial_glucose)
                    j_ax = np.argmax(ic_glutamine == initial_glutamine)
                    ax = axes[i_ax, j_ax]

                    # Extract the data for the test batch
                    mask = df.loc[:, "Batch ID"] == batch_id_test
                    t_test = df.loc[mask, "Time [h]"].to_numpy()
                    x_test = df.loc[mask, features].to_numpy()

                    # Perform multiple forecast simulations to estimate uncertainty
                    x_forecasts = []
                    for _ in range(n_simulations):
                        # Initialize the forecast using the known initial conditions.
                        x_forecast = [x_initial]

                        # Generate forecasts recursively.
                        while len(x_forecast) < t_test.shape[0]:

                            x_lag = x_forecast[::-1][:p].copy()

                            # At the beginning of the simulation there may be fewer than p available lagged vectors.
                            # If necessary, repeat the most recent state until p lagged vectors are available.
                            while len(x_lag) < p:
                                x_lag.append(x_lag[-1])

                            # Concatenate all lagged vectors into a single feature vector expected by the NVAR model.
                            x_lag = np.concatenate(x_lag, axis=0)
                            x_lag = np.expand_dims(x_lag, axis=0)

                            # Sample residual errors from the training data.
                            # This assumes the residuals behave like white noise.
                            white_noise = []
                            for j in range(x_cur_train_res.shape[1]):
                                white_noise.append(rng.choice(x_cur_train_res[:, j]))
                            white_noise = np.array([white_noise])

                            # Predict the next process state baseline
                            x_cur_baseline = model_gscv.predict(x_lag)

                            # Don't let the model predict values outside the range it has been trained on.
                            # k-NN has this behaviour by default. Polynomials do not.
                            x_cur_baseline = np.clip(x_cur_baseline, a_min=a_min, a_max=a_max)

                            # Add white noise
                            x_cur = x_cur_baseline + white_noise

                            # Prevent negative concentration predictions after white noise is added
                            x_cur = np.clip(x_cur[0], a_min=0, a_max=None)

                            x_forecast.append(x_cur)

                        x_forecast = np.array(x_forecast)

                        x_forecasts.append(x_forecast)

                        c_iter += 1
                        progress_bar(c_iter, n_iters)

                    x_forecasts = np.array(x_forecasts)

                    # Calculate the median forecast and prediction intervals at each time point.
                    x_forecast_pi_lower = np.quantile(x_forecasts, q=alpha / 2, axis=0)
                    x_forecast_median = np.quantile(x_forecasts, q=0.5, axis=0)
                    x_forecast_pi_higher = np.quantile(x_forecasts, q=1 - alpha / 2, axis=0)

                    # Calculate RMSE for the selected plotting variable
                    rmse_forecast = root_mean_squared_error(x_test[:, idx_fp], x_forecast_median[:, idx_fp])
                    rmse_forecasts.append(rmse_forecast)

                    message = f"RMSE: {rmse_forecast:.2f} {units}\n"
                    message += f"Initial:\n"
                    message += f"* GLC: {initial_glucose:.1f} mM\n"
                    message += f"* GLN: {initial_glutamine:.1f} mM\n"
                    message += f"* VCD: {initial_vcd:.2e} cells/mL\n"

                    # Extract the best hyperparameters
                    if model_type == "poly":
                        best_degree = model_gscv.best_params_["polynomialfeatures__degree"]
                        message += f"Degree: {best_degree}"
                    elif model_type == "knn":
                        best_n_neighbors = model_gscv.best_params_["kneighborsregressor__n_neighbors"]
                        best_weight = model_gscv.best_params_["kneighborsregressor__weights"]
                        message += f"k={best_n_neighbors}, {best_weight}"

                    # Plot the test values, forecast median, and prediction interval
                    ax.scatter(t_test, x_test[:, idx_fp], label="Test", s=10, color="tab:orange", edgecolors="black", zorder=3)
                    ax.plot(t_test, x_forecast_median[:, idx_fp], label=f"NVAR({p})", color="black", zorder=4)
                    ax.fill_between(t_test, x_forecast_pi_lower[:, idx_fp], x_forecast_pi_higher[:, idx_fp],
                                    label=f"{prediction_interval:.0%} PI", color="tab:blue", edgecolors="none", alpha=0.3,
                                    zorder=2)

                    # Display forecast error and initial conditions
                    ax.text(x=0.02, y=0.96, s=message, va='top', ha='left', transform=ax.transAxes, fontname="monospace",
                            fontsize=7)

                    # Track the maximum value needed for consistent subplot limits
                    y_max = min(10,max(y_max, np.max(x_test[:, idx_fp]), np.max(x_forecast_pi_higher[:, idx_fp])))

                # Apply consistent axis limits and formatting to all subplots
                y_range = y_max - y_min
                y_buffer = 0.05 * y_range

                for i in range(axes.shape[0]):
                    for j in range(axes.shape[1]):
                        axes[i, j].set_ylim(bottom=y_min - y_buffer, top=y_max + y_buffer)

                        if i == axes.shape[0] - 1:
                            axes[i, j].set_xlabel("Time [h]")
                            axes[i, j].xaxis.set_major_locator(MultipleLocator(48))

                        else:
                            axes[i, j].set_xticks([])

                        if j == 0:
                            axes[i, j].set_ylabel(feature_plot)
                        else:
                            axes[i, j].set_yticks([])

                        # Add the legend to only one subplot to avoid repetition
                        if i == 0 and j == 0:
                            axes[i, j].legend(loc="upper right", fontsize=7)

                # Save the figure
                fig.savefig(os.path.join("figures",f"figure_{model_type}_p{p:02d}_vcd_{int(vcd_level)}.png"))
                plt.close(fig)

            # Calculate and report the forecast error
            rmse_mean = np.mean(rmse_forecasts)
            rmse_sd = np.std(rmse_forecasts)

            record = (model_type, p, n_simulations, rmse_mean, rmse_sd)
            records.append(record)

    cols_export = ["Model", "p", "N simulations", f"RMSE (mean) [{units}]", f"RMSE (SD) [{units}]"]
    df_export = pd.DataFrame.from_records(records, columns=cols_export)
    df_export.to_csv(os.path.join("tables", "rmse_results.csv"), index=False)

#Following code creates model using best hyperparameters and trained on entire training set.
#Using this new model, forecasts are made using data from the 3 isolated test batches.
best_p = 3
best_degree = 2

#Build training dataset using all training batches
x_lag_train, x_cur_train, _, b_cur_train = generate_x_lag_cur_var(p=best_p,batch_ids=train_batch_ids,df=df,features=features)

final_model = make_pipeline(StandardScalerVAR(p=best_p),PolynomialFeatures(degree=best_degree,include_bias=False),LinearRegression())
final_model.fit(x_lag_train, x_cur_train)

#Residuals for uncertainty estimation
x_cur_train_pred = final_model.predict(x_lag_train)
x_cur_train_res = x_cur_train_pred - x_cur_train

a_min = np.min(x_cur_train, axis=0)
a_max = np.max(x_cur_train, axis=0)

fig, axes = plt.subplots(1,3,figsize=(15, 4),dpi=300,layout="constrained")

for ax, batch_id_test in zip(axes, test_batch_ids):

    mask = df["Batch ID"] == batch_id_test

    t_test = df.loc[mask, "Time [h]"].to_numpy()
    x_test = df.loc[mask, features].to_numpy()
    x_initial = x_test[0]
    x_forecasts = []

    for _ in range(n_simulations):

        x_forecast = [x_initial]

        while len(x_forecast) < len(t_test):

            x_lag = x_forecast[::-1][:best_p].copy()

            while len(x_lag) < best_p:
                x_lag.append(x_lag[-1])

            x_lag = np.concatenate(x_lag)
            x_lag = np.expand_dims(x_lag, axis=0)

            white_noise = []

            for j in range(x_cur_train_res.shape[1]):
                white_noise.append(rng.choice(x_cur_train_res[:, j]))

            white_noise = np.array([white_noise])

            x_cur = final_model.predict(x_lag)
            x_cur = np.clip(
                x_cur,
                a_min=a_min,
                a_max=a_max
            )

            x_cur = x_cur + white_noise
            x_cur = np.clip(x_cur[0], 0, None)

            x_forecast.append(x_cur)

        x_forecasts.append(np.array(x_forecast))

    x_forecasts = np.array(x_forecasts)
    x_lower = np.quantile(x_forecasts,alpha/2,axis=0)
    x_median = np.quantile(x_forecasts,0.5,axis=0)
    x_upper = np.quantile(x_forecasts,1-alpha/2,axis=0)

    rmse = root_mean_squared_error(x_test[:, idx_fp],x_median[:, idx_fp])

    ax.scatter(t_test, x_test[:, idx_fp],color="tab:orange",edgecolors="black",s=10,label="Test")
    ax.plot(t_test,x_median[:, idx_fp],color="black",label="Forecast")
    ax.fill_between(t_test,x_lower[:, idx_fp],x_upper[:, idx_fp],alpha=0.3,color="tab:blue",label="95% PI")
    ax.set_title(f"Batch {batch_id_test}\nRMSE={rmse:.3f}")
    ax.set_xlabel("Time [h]")
    ax.set_ylabel(feature_plot)
    ax.xaxis.set_major_locator(MultipleLocator(48))

axes[0].legend()
fig.savefig(os.path.join("figures","test_batch_forecasts.png"))
plt.close(fig)


#
#The following code tests many I.Cs. within the ranges that were studied in the lab.
#The code forecasts using the I.Cs. the final mAb concentrations as well as the time at which they are achieved.
#

#Ranges to be studied are set.
glucose_values = np.linspace(5, 35, 31)
glutamine_values = np.linspace(1, 7, 12)
vcd_values = np.linspace(200000, 1400000, 25)
total_ics = len(glucose_values)*len(glutamine_values)*len(vcd_values)
current_ic = 0
downtime_d = 1.0

#Time is set to 672h as that is what was performed in the lab. Going beyond might yield unreliable results.
max_time = 672
t_forecast = np.arange(0, max_time + 24, 24)
n_timepoints = len(t_forecast)

records_opt_stp = []
records_opt_dr = []

#Nested for-loop iterates over entire range of I.Cs. defined above.
for glc in glucose_values:
    for gln in glutamine_values:
        for vcd in vcd_values:

            current_ic += 1
            print(f"ICs tested: {current_ic}/{total_ics}")

            x_initial = np.array([glc, gln, 0.0, 0.0, vcd, vcd, 0.0])

            # Stores results from repeated forecast simulations.
            stp_harvest_times = []
            stp_mabs = []
            stp_values = []
            stp_profits = []
            stp_space_time_profits = []
            stp_space_time_yields = []

            dr_harvest_times = []
            dr_mabs = []
            dr_values = []
            dr_profits = []
            dr_space_time_profits = []
            dr_space_time_yields = []

            # Repeated simulations are performed to estimate prediction intervals.
            for _ in range(n_simulations):

                x_forecast = [x_initial.copy()]

                while len(x_forecast) < n_timepoints:

                    x_lag = x_forecast[::-1][:best_p]

                    while len(x_lag) < best_p:
                        x_lag.append(x_lag[-1])

                    x_lag = np.expand_dims(np.concatenate(x_lag), axis=0)

                    # Residual errors from the training data are sampled and treated as white noise.
                    white_noise = []

                    for j in range(x_cur_train_res.shape[1]):
                        white_noise.append(rng.choice(x_cur_train_res[:, j]))

                    white_noise = np.array([white_noise])

                    x_next = final_model.predict(x_lag)
                    x_next = np.clip(x_next, a_min=a_min, a_max=a_max)

                    # White noise is added to the forecast.
                    x_next = x_next + white_noise

                    # Negative concentrations are prevented.
                    x_next = np.clip(x_next[0], a_min=0, a_max=None)

                    x_forecast.append(x_next)

                x_forecast = np.array(x_forecast)

                # Profile of all mAb values are extracted. Cost calculations are done below.
                # For every time point, associated cost is calculated using mAb value at that time.
                # Profiles for the cost values are made.
                mab_profile = x_forecast[:, idx_fp]

                cost = 10 * glc + 20 * gln + 0.0005 * vcd

                culture_value_profile = 1000 * mab_profile
                profit_profile = culture_value_profile - cost

                time_days = t_forecast / 24

                space_time_profit_profile = profit_profile / (time_days + downtime_d)

                #
                # Following sections finds best harvest time using max. space-time profit criteria to calculate costs/profit.
                #

                # "Best" harvest time point for the I.C. is calculated by taking maximal value of space-time profit.
                harvest_idx_stp = np.argmax(space_time_profit_profile)
                harvest_time_d = time_days[harvest_idx_stp]

                best_mab = mab_profile[harvest_idx_stp]
                culture_value = culture_value_profile[harvest_idx_stp]
                profit = profit_profile[harvest_idx_stp]
                space_time_profit = space_time_profit_profile[harvest_idx_stp]
                space_time_yield = best_mab / (harvest_time_d + downtime_d)

                stp_harvest_times.append(harvest_time_d)
                stp_mabs.append(best_mab)
                stp_values.append(culture_value)
                stp_profits.append(profit)
                stp_space_time_profits.append(space_time_profit)
                stp_space_time_yields.append(space_time_yield)

                #
                # Following section calculates costs/profit based on finding point of diminishing return.
                #

                # Rate of mAb production is calculated between each time point using linear slope equation.
                dmab_dt = np.diff(mab_profile) / np.diff(t_forecast)

                # If increase of mAb prod. is less than 5% of max. rate, enough growth time has been considered to be allocated.
                threshold = 0.05 * np.max(dmab_dt)
                harvest_idx_dr = len(mab_profile) - 1

                for i, slope in enumerate(dmab_dt):
                    if slope < threshold:
                        harvest_idx_dr = i + 1
                        break

                harvest_time_d = time_days[harvest_idx_dr]

                best_mab = mab_profile[harvest_idx_dr]
                culture_value = culture_value_profile[harvest_idx_dr]
                profit = profit_profile[harvest_idx_dr]

                space_time_profit = profit / (harvest_time_d + downtime_d)
                space_time_yield = best_mab / (harvest_time_d + downtime_d)

                dr_harvest_times.append(harvest_time_d)
                dr_mabs.append(best_mab)
                dr_values.append(culture_value)
                dr_profits.append(profit)
                dr_space_time_profits.append(space_time_profit)
                dr_space_time_yields.append(space_time_yield)

            # 95% prediction intervals and median values are calculated from the forecast simulations.
            stp_harvest_time = np.quantile(stp_harvest_times, 0.5)
            stp_harvest_lower = np.quantile(stp_harvest_times, alpha / 2)
            stp_harvest_upper = np.quantile(stp_harvest_times, 1 - alpha / 2)

            stp_mab = np.quantile(stp_mabs, 0.5)
            stp_mab_lower = np.quantile(stp_mabs, alpha / 2)
            stp_mab_upper = np.quantile(stp_mabs, 1 - alpha / 2)

            stp_value = np.quantile(stp_values, 0.5)
            stp_value_lower = np.quantile(stp_values, alpha / 2)
            stp_value_upper = np.quantile(stp_values, 1 - alpha / 2)

            stp_profit = np.quantile(stp_profits, 0.5)
            stp_profit_lower = np.quantile(stp_profits, alpha / 2)
            stp_profit_upper = np.quantile(stp_profits, 1 - alpha / 2)

            stp_space_time_profit = np.quantile(stp_space_time_profits, 0.5)
            stp_space_time_profit_lower = np.quantile(stp_space_time_profits, alpha / 2)
            stp_space_time_profit_upper = np.quantile(stp_space_time_profits, 1 - alpha / 2)

            stp_space_time_yield = np.quantile(stp_space_time_yields, 0.5)
            stp_space_time_yield_lower = np.quantile(stp_space_time_yields, alpha / 2)
            stp_space_time_yield_upper = np.quantile(stp_space_time_yields, 1 - alpha / 2)

            records_opt_stp.append((glc, gln, vcd, stp_harvest_time, stp_harvest_lower, stp_harvest_upper, stp_mab, stp_mab_lower,stp_mab_upper, cost, stp_value, stp_value_lower, stp_value_upper, stp_profit, stp_profit_lower,stp_profit_upper, stp_space_time_profit, stp_space_time_profit_lower, stp_space_time_profit_upper,stp_space_time_yield, stp_space_time_yield_lower, stp_space_time_yield_upper))

            dr_harvest_time = np.quantile(dr_harvest_times, 0.5)
            dr_harvest_lower = np.quantile(dr_harvest_times, alpha / 2)
            dr_harvest_upper = np.quantile(dr_harvest_times, 1 - alpha / 2)

            dr_mab = np.quantile(dr_mabs, 0.5)
            dr_mab_lower = np.quantile(dr_mabs, alpha / 2)
            dr_mab_upper = np.quantile(dr_mabs, 1 - alpha / 2)

            dr_value = np.quantile(dr_values, 0.5)
            dr_value_lower = np.quantile(dr_values, alpha / 2)
            dr_value_upper = np.quantile(dr_values, 1 - alpha / 2)

            dr_profit = np.quantile(dr_profits, 0.5)
            dr_profit_lower = np.quantile(dr_profits, alpha / 2)
            dr_profit_upper = np.quantile(dr_profits, 1 - alpha / 2)

            dr_space_time_profit = np.quantile(dr_space_time_profits, 0.5)
            dr_space_time_profit_lower = np.quantile(dr_space_time_profits, alpha / 2)
            dr_space_time_profit_upper = np.quantile(dr_space_time_profits, 1 - alpha / 2)

            dr_space_time_yield = np.quantile(dr_space_time_yields, 0.5)
            dr_space_time_yield_lower = np.quantile(dr_space_time_yields, alpha / 2)
            dr_space_time_yield_upper = np.quantile(dr_space_time_yields, 1 - alpha / 2)

            records_opt_dr.append((glc, gln, vcd, dr_harvest_time, dr_harvest_lower, dr_harvest_upper, dr_mab, dr_mab_lower, dr_mab_upper,cost, dr_value, dr_value_lower, dr_value_upper, dr_profit, dr_profit_lower, dr_profit_upper,dr_space_time_profit, dr_space_time_profit_lower, dr_space_time_profit_upper, dr_space_time_yield,dr_space_time_yield_lower, dr_space_time_yield_upper))

cols = [
    "Initial Glucose [mM]",
    "Initial Glutamine [mM]",
    "Initial VCD [cells/mL]",
    "Harvest Time [d]",
    "Harvest Time PI Lower [d]",
    "Harvest Time PI Upper [d]",
    "mAb Median [mg/L]",
    "mAb PI Lower [mg/L]",
    "mAb PI Upper [mg/L]",
    "Cell Culture Cost [$/L]",
    "Cell Culture Value Median [$/L]",
    "Cell Culture Value PI Lower [$/L]",
    "Cell Culture Value PI Upper [$/L]",
    "Profit Median [$/L]",
    "Profit PI Lower [$/L]",
    "Profit PI Upper [$/L]",
    "Space-Time Profit Median [$/(L*d)]",
    "Space-Time Profit PI Lower [$/(L*d)]",
    "Space-Time Profit PI Upper [$/(L*d)]",
    "Space-Time Yield Median [mg/(L*d)]",
    "Space-Time Yield PI Lower [mg/(L*d)]",
    "Space-Time Yield PI Upper [mg/(L*d)]"
]

#Max. space-time profit based results export.
df_opt_stp = pd.DataFrame(records_opt_stp, columns=cols)
df_opt_stp.sort_values("Space-Time Profit Median [$/(L*d)]", ascending=False, inplace=True)
df_opt_stp.to_csv(os.path.join("tables", "optimization_results_stp.csv"), index=False)

#Diminishing returns optimization results export
df_opt_dr = pd.DataFrame(records_opt_dr, columns=cols)
df_opt_dr.sort_values("Space-Time Profit Median [$/(L*d)]", ascending=False, inplace=True)
df_opt_dr.to_csv(os.path.join("tables", "optimization_results_dr.csv"), index=False)

