# Optimization of Initial Conditions for Monoclonal Antibody Production Using Time Series Forecasting
Monoclonal antibodies (mAb) are antibodies that are made from uniquely cloned white blood cells. They are an important part of newly developed cancer treatments, as they can mark cancer cells for destruction by the immune system. This project uses time series forecasting to optimize the initial conditions of a monoclonal antibody growing system. The goal of doing so is to maximise the space-time profit of the monoclonal antibody production process. 

## Highlights
-	Trained different non-linear vector autoregression (NVAR) models for time series forecasting
-	Identified “best” non-linear vector autoregression model by type (poly. Vs kNN) and hyperparameters (p, degree, k)
-	Optimized space-time profit and initial conditions via 2 distinct approaches; maximal mAb concentration achieved vs. point of diminishing return approach.
## Environment 
- python=3.14.7
  - numpy=2.5.2
  - pandas=3.0.5
  - scikit-learn=1.9.0
  - scipy=1.18.0
  - matplotlib=3.11.0
## Code Design
The following section discuses the general workflow that was used to generate and use the time forecasting NVAR models. The initial basis of the workflow was adapted from code developed by Chahal, S. (2026) [1]. 
### Classes and Functions Used
To facilitate the creation of the main workflow, a custom class and 2 custom functions were used and adapted. These were sourced from ml-appl-biochem-eng on GitHub and used without major modification. 

First, the *StandardScalarVAR()* class was used. This class plays a very similar role to *StandardScaler()* from the scikit-learn library. Unlike *StandardScaler()* though, which computes scaling statistiques for each feature column independantly, *StandardScalarVAR()*applies the same scaling statistiques to all lagged value columns of the same process variable. This makes sure the standardization of the lagged values is consistent for one process variable. 

Next, *generate_x_lag_cur_var()* was used to generate the matrices necessary to train the NVAR models. The function takes the VAR order, *p*, the data frame containing all the time series points, as well as the batch I.Ds. to be processed and generates a predictor matrix containing the previous *p* observations of every process variable. A corresponding target matrix is also made for each predictor matrix, containing the current observations. For example, the generated *x_lag* and *x_cur* for a data set of 3 process variables and 5 time points, with *p* of 3 would look something like:

x_lag =
[

 [x1(2), x2(2), x3(2), x1(1), x2(1), x3(1), x1(0), x2(0), x3(0)],
 
 [x1(3), x2(3), x3(3), x1(2), x2(2), x3(2), x1(1), x2(1), x3(1)]
 
]

x_cur =
[

 [x1(3), x2(3), x3(3)],
 
 [x1(4), x2(4), x3(4)]
 
]

Where the rows in *x_lag* represent the lagged values for predicting the the values in the same row of *x_cur*.

A *progress_bar* function is also used. This function simply prints and updates a progress bar in the console for every forecast simulation performed to track the progress of the uncertainty predictions that are done.
### Initial Data Processing (lns 17-81)
Several important parameters need to be defined before executing the main workflow. The values for the maximum lagged observations *p*, number of cross validation splits, and the maximal value for the degree of polynomial and *k* to be tested are set. These are then used to generate the dictionaries/parameter grids that contain the hyperparameters to be tested later in grid search CV (lns 33 and 36). The alpha value/prediction level for uncertainty is also set. 

Batch I.Ds. for the training, testing and overall data sets are manually inputted as lists (lns 46-48). A for-loop (ln 53) then iterates over all the batch I.Ds. and adds the associated CSV file for each I.D. to a single pandas data frame. The features are then added to their own data frame (ln 61).

Lines 64 to 76 sets parameters important for the generation of the plotting grids of the batch data versus the modeled forecasts. The target to be plotted is first identified (lns 64-68). Then, the initial conditions that were used to generate the laboratory data results are set in numpy arrays (lns 71-73) to be used later to identify the different plots. These are set this way as the actual initial conditions for individual batches might differ slightly between them. The “dimension” of the plot grid is also set such that each combination of glutamine and glucose initial conditions is present on one figure (lns 75-76).
### NVAR Model Training (lns 82-291)
Non-linear vector autoregression (NVAR) is a time-series forecasting approach in which the current state of a process is predicted using the previous p process states. Unlike conventional vector autoregression (VAR), which relies on linear relationships between variables, NVAR incorporates non-linear regression models to predict future process states. This allows more complex relationships between process variables to be captured, making NVAR particularly well suited for biological systems where interactions between variables are often highly non-linear.

The following section of the code is used to train both polynomial and kNN NVAR models with different combinations of hyperparameters. For each model type / *p* -value/VCD initial condition combination, each iterated over with a nested for-loop structure (lns 84-89), “leave-one-out” batch testing is performed. 

Inside the main nested loop is another for-loop that iterates over each batch I.D. inside the training set. One by one, the actual training set used for grid search cross validation is generated by using the *generate_x_lag_cur_var()* function while omitting the current *batch_id_test* (lns 101-104). The model type is then selected based on the current iteration of the for-loop at line 84 and is used to select the proper pipeline for the model type. A grid search cross-validation algorithm is then used to evaluate the different possible hyperparameter (degree for polynomials, *k* for kNN). Once this is done, the model is fitted using the lagged data from 26/27 training batches. *GroupKFold()* is used to ensure there is no overlap between the folds. This is usually important when dealing with lagged values, so that data from different batches does not get mixed up.

Once the model has been fitted, residuals values between predicted and observed training data are calculated (ln 140). These are later used to calculate the prediction intervals on the data. Lines 148 to 165 then identify which subplot the excluded test batch belongs to and sets the correct display parameters for that subplot. The actual initial condition for the excluded test batch is also extracted, to be used later for forecasting.
Finally, a recursive algorithm is used to generate a forecast based on the excluded test batch’s initial conditions. At each time point, the most recent process states are put in a lagged feature vector (ln 174-183) and then fed to the NVAR model (ln 193)  to predict the next process state. White noise is added to the forecast by randomly sampling from the training residuals, under the assumption that the residuals behave as white noise (lns 187-190, 200). The new *x_cur* generated is appended to the *x_forecast* array, and the recursive loop continues until the forecast has as many time points as the test batch. 

This forecasting procedure is performed multiple times, with the number of simulations performed being set at the beginning of the code (ln 18), with the code currently doing the forecasting 30 times. Once all the simulations have been done, the median forecast as well as the prediction intervals are calculated for each time point, using  the Numpy *quantile()* function to calculate the 97.5th and 2.5th percentiles used as upper and lower bounds respectively for the interval. Finally, the RMSE between the forecasted and observed data is also calculated (lns 222-223). 

The remaining code in this section (lns 225-291) simply exports the median forecasts, predictions intervals and observed data to the appropriate subplot grid. The mean RMSE results, as well as their standard deviations,  for each *p* -value and model type combination is also exported as a CSV file. 
## Forecasting on Isolated Test Batches (lns 293-374)
The next section uses the “best” NVAR model identified in the previous section to forecast data from batches that were not used during model training. Specifically, forecasts were generated using the 3 batches defined on line 47. This was done to evaluate wether or not the model could accurately predict mAb production from previously unseen data.

The “best” hyperparameters were already determined and are hard coded this time as *best_p* and *best_degree*. The model is then retrained using these parameters, this time on the complete training data set (lns 295-302). The residuals for the model are also calculated once again for use in uncertainty estimation during forecasting.

The forecasting procedure remains largely unchanged from the training portion of the program. The only major difference is in the highest level for-loop; since only 3 specific batches with 3 sets of I.Cs. are used, only a single for-loop is required to iterate over the 3 batch I.Ds. The same recursive forecasting methodology, uncertainty estimation procedure, prediction interval calculation, and plotting routines are then applied to generate and evaluate forecasts for each test batch. 
### Space-Time Profit Optimization (lns 382-599)
Once the model has been shown to be adequate, it can be used to test a wide range of initial conditions. First, the set of initial conditions to test is found. Numpy’s linspace() function is used to create arrays of evenly spaced values of glucose, glutamine and VCD to use (lns 383-385). The time points are also set to be spread out over a period of 672 hours (28 days), which is equivalent to the time used to generate the laboratory batches. A nested for-loop then iterates over each possible combination of initial conditions and performs the forecasting algorithm the same as was done previously. To account for uncertainty in the model predictions, residual errors sampled from the training data are added as white noise during forecasting. As a result, multiple forecast simulations are performed for each set of initial conditions, allowing prediction intervals to be calculated on the calculated performance metrics. Of note, for the parameters that were not necessarily studied to develop the model, their starting value was assumed to be equal to 0, except for TCD, which was assumed to start at the same value as VCD. These assumptions had to be made due to a lack of better information being available. Based on the batch data that is seen, the assumptions seem to be reasonable.

Once a forecast has been obtained, its various costs, as well as the space-time profit and yield, can be calculated. First, the profile of mAb concentration is extracted, and the cell culture cost can be calculated for those initial conditions (lns 461-463). Next, a profile of the value of the culture and, by extension, a profile of its profit can be found (lns 465-466). Finally, the time points can be used in conjunction with the profit profile to calculate a final profile for the space-time profit of the culture (lns 468-470).

With this information, the “optimal” harvest time is determined using one of two approaches. The first approach consists of directly identifying the point at which space-time profit is maximized, where the time point at which this occurs can be found easily using np.argmax(space_time_profit_profile). With the optimal time point identified, the corresponding culture value, profit, space-time profit and space-time yield can be calculated (lns 477-491).

The other approach consists of determining when the production of mAb becomes less than 5% of its maximal value, reaching a sort of “point of diminishing return”. The production rate profile is found by calculating the slope between the mAb concentration time points, and the point of diminishing returns is found by iterating over it and identifying the point at which it reaches the threshold (lns 498-509). Once this is done, the costs, profit and yield are calculated in the same manner as before.

Finally, the optimal harvest metrics obtained from each forecast simulation are stored in arrays. These simulated results are then used to calculate the median values and 95% prediction intervals for the harvest time, culture value, space-time profit and space-time yield. The results are all exported to CSV files, one for the maximum space-time profit approach and one for the diminishing returns approach (lns 525-599).
## Analysis
### Choice of Gathered Laboratory Data
Due to time and monetary constraints, there was a limited amount of laboratory testing that could be performed. This made it so particular attention needed to be given in choosing the initial conditions of the mAb cultures produced. Overall, there was a budget for approximately 30 batches to be grown.

The following approach was taken for selecting the initial growing conditions. First, each parameter for which the initial conditions were to be optimized would be varied over 3 values; one low value, one intermediate value, and one high value. With 3 varied parameters (glucose, glutamine, VCD), this creates 27 total possible combinations of starting conditions. This approach would at least give a snapshot of the behavior of mAb production for the entire range of reasonably “doable” laboratory tests. The following values were used:

-	Glucose: 5 mM, 20 mM, 35 mM
-	Glutamine: 1 mM, 4 mM, 7mM
-	VCD: 200 000 cells/mL, 800 000 cells/mL, 1 400 000 cells/mL

This also allowed for 3 replicate runs to be performed. Runs with the low-low-low, intermediate-intermediate-intermediate and high-high-high were done once again. This was useful for determining if the final, optimized model could correctly forecast the process’s state with data it had never seen before, over a wide range of possible initial conditions.
### Model Architecture Choice
Due to the temporal component of the process being studied, it seemed obvious to use a regression technique that incorporates time into its algorithm. Using a standard polynomial, for example, could potentially be used to model the output result based on initial conditions, but it would be difficult to use to determine the necessary growth time required for the process to achieve those outputs without either adding. Behavior like delayed effects and nutrient consumption would also be difficult to model without considering the processes history in the model.

Once the NVAR approach was selected, the non-linear component still had to be chosen, hence the training section of the main program. Polynomial and kNN distance-based models were therefore compared. Lagged values up to *p* =5 were tested, with polynomial degrees up to 4 and *k* values up to 6. RMSE was used as the comparison metric between the model and hyperparameter combinations. The results were quite clear as to what the best model was. 

|poly|1  |30 |0.22082612290146297|0.11655390714218682|
|----|---|---|-------------------|-------------------|
|poly|2  |30 |0.14754088095344797|0.07484373825523465|
|poly|3  |30 |0.12775928737479383|0.07571345032435876|
|poly|4  |30 |0.2522673436218562 |0.24589888743654134|
|knn |1  |30 |0.20862594665685494|0.13175773223020412|
|knn |2  |30 |0.20355752812330902|0.1331696385008638 |
|knn |3  |30 |0.22474563247763135|0.1558101911121066 |
|knn |4  |30 |0.24158191050480138|0.16324409268616002|

The table above demonstrates that the polynomial approach with *p* =3 has the best mean RMSE results of all tested, with it being 40% to 50% lower than any results achieved with kNN. It also has one of the lowest standard deviations for RMSE, showing consistency in the results. From the generated forecast plots, we can also see that in every single case, a polynomial of degree 2 gave the best results, based on grid search cross-validation. It is also interesting to note that, for both approaches, using 4 or more lagged valued generated very unstable results with wide prediction intervals, as can be seen below. Here is an example with the polynomial approach.

![Poly. VCD 800k, p=04 plot](figures/figure_poly_p04_vcd_800000.png "Example of poor model when p=4, VCD=800k, with polynomial of degree 2")

We can also argue the polynomial approach is better qualitatively. For the same amount of lagged values used, kNN often had more forecasts deviating significantly from the observed laboratory results. For example, lets compare the results for polynomial and kNN models with *p* =3:
Polynomial:

![Poly. VCD 200k](figures/figure_poly_p03_vcd_200000.png "p=3, VCD=200k, with polynomial of degree 2")

![Poly. VCD 800k](figures/figure_poly_p03_vcd_800000.png " p=3, VCD=800k, with polynomial of degree 2")

![Poly. VCD 1400k](figures/figure_poly_p03_vcd_1400000.png " p=3, VCD=1400k, with polynomial of degree 2")

kNN:

![kNN VCD 200k](figures/figure_knn_p03_vcd_200000.png " p=3, VCD=200k, with kNN of 6 neighbours")

![kNN VCD 800k](figures/figure_knn_p03_vcd_800000.png " p=3, VCD=800k, with kNN of 6 neighbours")

![kNN VCD 1400k](figures/figure_knn_p03_vcd_1400000.png " p=3, VCD=1400k, with kNN of 6 neighbours")

Generally, it’s shown above that kNN tends to underestimate mAb production for several initial conditions compared to the polynomial version of the NVAR model. As such, the polynomial approach, using *p* =3 and a degree of 2.
### Model Limitations
The model’s main limitation pertains to its applicable range. The model should only be used when the initial conditions are within the range that was studied during model training. Furthermore, plotting showed that the model tended to be less reliable when dealing with initial conditions that where all in the extremely low or extremely high range. At the studied low limit glucose, glutamine and VCD, the model tends to significantly overestimate mAb production. At the high limit of glucose, glutamine, and VCD, the model’s prediction interval becomes very wide, but the median forecast does remain close to the observed data. This can be seen in the figures already presented above, but also in the forecasting using the isolated replicate test batches seen below:
![Test Batches]( tsf-mAb-optimization/figures/test_batch_forecasts.png at main · matrac-1/tsf-mAb-optimization"Forecats compared to isolated test batches")

As such, results should be taken with a grain of salt when initial conditions are shown as being:
-	VCD < 800 000 and glucose < 20 and glutamine < 4
-	VCD > 800 000 and glucose > 20 and glutamine > 4

## Initial Conditions Analysis
Using the maximum space-time profit (STP) and diminishing returns (DR) approaches, the model can be used to predict the profitability of mAb cell culture growth based on initial conditions and harvest time. The following sections compares the results obtained from both methods and analyses which initial conditions encourage mAb growth the most. Please see the tables in https://github.com/matrac-1/tsf-mAb-optimization/tree/main/tables to see the results for each combination of initial results tested, presented in descending order of space-time profit, for both STP and DR methods.
### Initial Glucose
Generally, moderate to high initial glucose levels resulted in better outcomes in terms of final mAb concentration and space-time profit. For both analyses, the top 5 outcomes ranked by space-time profit varied from 15 to 20 mM in initial concentration. By extension, most poor outcomes (bottom 5 results) were the ones with the lowest initial glucose concentration possible, around 5 mM. The results also show that over saturating the culture in glucose initially does not necessarily yield better results, as none of the top 5 performing runs had glucose levels above 20 mM.
### Initial VCD
Low to intermediate VCD levels were also shown to have a positive impact on space-time profit. For the STP approach, the top 4 results were achieved with VCD levels ranging from 200 000 cells/mL to 350 000 cells/mL. The 5th best approach was achieved with 500 000 cells/mL. The DR approach showed higher VCD levels were necessary, ranging between 350 000 cells/mL to 600 000 cells/mL for the top 5 runs. The STP approach favoring lower VCD does make sense, as increasing VCD represents a significant increase in production costs, having a direct impact on the space-time profit that is used as the performance metric. On the other hand, the DR approach only looks at mAb production as its metric, meaning the effect on profitability does not have as much importance on the result. 
### Initial Glutamine
The top 5 runs for both methods showed glutamine initial concentrations ranging from 2.1 to 3.8 mM. Furthermore, like glucose, most of the poor runs for both approaches had high levels of glutamine. This suggests that keeping glutamine levels low to moderate is better for profitability, meaning the increase in profit is overcome by the increase in production costs.
### Best Harvest Times
For STP, the best maximum space-time profits were achieved after 10 to 11 days. For the DR approach, the point of diminishing returns was usually achieved after 7 to 8 days. This difference makes sense, as mAb production naturally begins to slow down before it reaches its maximum value. 

It should be noted that the STP approach, overall, showed much better space-time profit results, going from 20 $ /(L * D) for DR to 30 $/(L * D)  for STP.

### Final Recommendation
Since STP space-time and overall profits are significantly better for little difference in harvest time, the set of initial conditions below would be recommended to obtaine the best results. Please note these conditons are the *second* best according to the analysis. These were chosen as the #1 result from STP fell close to the range of unreliable results for the model used discussed in the analysis section.

|Initial Condition      |Value |
|-----------------------|------|
|Initial Glucose (mM)   |19    |
|Initial Glutamine (mM) |2.64  |
|Initial VCD (cells/mL) |350000|
|Harvest Time (d)       |10    |
|Cell Culture Cost ($/L)|417.73|

Resulting in the following:

|Parameter                  |PI Lower|Median|PI Upper|
|---------------------------|--------|------|--------|
|mAb (mg/L)                 |0.64    |0.79  |0.98    |
|Cell Culture Value ($/L)   |637.20  |790.22|977.20  |
|Profit ($/L)               |219.47  |372.50|559.47  |
|Space-Time Profit ($/(L·d))|21.08   |31.16 |39.16   |
|Space-Time Yield (mg/(L·d))|0.051   |0.068 |0.092   |
 
## References
[1] Chahal, S. (2026). ml-appl-biochem-eng. GitHub repository.
https://github.com/Shawn-Chahal/ml-appl-biochem-eng



