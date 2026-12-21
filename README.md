**From sensors to engine health: a digital twin for fault diagnosis and model updating of a turbojet engine**

This Digital Twin detects faults in the compressor and turbine of a simulated turbojet, identifies the fault type, and estimates how large the efficiency losses are, with their uncertainty. The engine is the dynamic gas turbine example of [NASA T-MATS](https://github.com/nasa/T-MATS) in MATLAB/Simulink.

This is a student project for the course *Digital Twin for Health and Usage Monitoring* at Politecnico di Milano. All data is simulated.

![Posterior of the two efficiency losses](figs/fig_ch4_posterior.png)

## How it works
| Step | Question | Method |
|---|---|---|
| 1. Signals and features | What do the sensors show? | 5 sensors (fuel flow, pressure and temperature after the compressor and after the turbine), averaged over 2 time windows: 10 features |
| 2. Detection | Is something wrong? | Mahalanobis distance from the healthy baseline, 99th percentile threshold |
| 3. Classification | Which fault is it? | Neural network, tested on fault severities it was not trained on |
| 4. Surrogate | Can the model run faster? | Neural network trained on 121 Simulink runs, tested on 30 others |
| 5. Model updating | How large is the loss? | Bayesian inference with Metropolis-Hastings MCMC |

Four faults are simulated, each from 0.5 % to 5 %: loss of efficiency and loss of flow capacity, in the high-pressure compressor (HPC) and in the high-pressure turbine (HPT).

## Results
**Detection and classification**
- False alarm rate on unseen healthy data: 2.2 %
- All simulated faults above 1 % are detected; smaller ones are sometimes missed
- Accuracy of detection and classification together: 96.2 % on 900 unseen samples

| Class | Correct |
|---|---|
| Healthy | 97.8 % |
| HPC efficiency | 93 % |
| HPT efficiency | 93 % |
| HPC flow capacity | 98 % |
| HPT flow capacity | 93 % |

![Confusion matrix](figs/fig_ch2_confusion.png)

**Surrogate**
- The error is below 0.3 % of the sensor scatter for every feature
- About 6 ms per call, against about 2.7 s for one Simulink run

**Model updating** (example engine)
| Efficiency loss | True | Median | 95 % interval |
|---|---|---|---|
| HPC | 3.00 % | 3.01 % | 2.28 to 3.78 % |
| HPT | 1.50 % | 1.43 % | 0.79 to 2.05 % |
| HPC + HPT | 4.50 % | 4.44 % | 4.20 to 4.67 % |

The total loss is known well, but its split between compressor and turbine is uncertain, because both faults change the sensors in a similar way (correlation -0.96).

The procedure was repeated on 30 simulated engines. The 95 % interval contained the true value in 29 of 30 cases for both losses.

![True and estimated losses for 30 engines](figs/fig_ch4_repeat.png)

## Requirements
- MATLAB and Simulink (tested with R2026a)
- Deep Learning Toolbox
- Statistics and Machine Learning Toolbox
- [NASA T-MATS](https://github.com/nasa/T-MATS) and a C compiler supported by MATLAB

## Getting started
1. Download T-MATS and run `Install_TMATS` from its `Trunk` folder.
2. Copy `tmats_hums_workflow.m`, `likelihoodFnc.m` and `Engine_Work.slx` into `Trunk/TMATS_Examples/Example_GasTurbine_Dyn`.
3. In section 0 of `tmats_hums_workflow.m`, set `exampleDir` to the path of that folder.
4. Run the script **one section at a time** (Ctrl+Enter), starting with section 0.

| Section | What it does | Approximate time |
|---|---|---|
| 0 | Setup | under 1 min |
| 1 | Sensor response to each fault | under 1 min |
| 2 | Simulates 61 engines | 3 min |
| 3 | Adds sensor errors, extracts features | seconds |
| 4 | Detection and classification | seconds |
| 5 | Simulates 151 engines for the surrogate | 7 min |
| 6 | Trains the surrogate | under 1 min |
| 7 | MCMC for one engine | 4 min |
| 8 | MCMC for 30 engines (run section 7 first, in the same session) | 16 to 24 min |
| 9 | Saves the figures in `figs/` | under 1 min |

Each section from 2 to 8 saves its results in a `.mat` file. These files are not included here, because the script creates them.

## Files
```
tmats_hums_workflow.m   main script, sections 0 to 9
likelihoodFnc.m         Gaussian log-likelihood used by the MCMC
Engine_Work.slx         engine model, based on the T-MATS example
figs/                   figures
LICENSE-T-MATS          Apache 2.0 licence of T-MATS
```

## Limitations
- The data is simulated, and the model has not been validated against a real engine.
- The sizes of the sensor errors are assumed. Detection results depend directly on them.
- Only one operating profile is used: sea level, 10,000 rpm slowing down to 9,000 rpm.
- Detection and classification were tested on single faults only.
- Model updating estimates the two efficiency losses only, and assumes that the flow capacities are healthy.
- The 30-engine test uses the same type of sensor error that the MCMC assumes, so it does not show robustness to a different one.

**Possible next step:** repeat the estimate over many flights and follow how the losses grow, to predict the remaining useful life.

## Credits
The engine model is based on the gas turbine example of [T-MATS](https://github.com/nasa/T-MATS) (Toolbox for the Modeling and Analysis of Thermodynamic Systems), developed by NASA and released under the Apache 2.0 licence. This project is not affiliated with or endorsed by NASA.
