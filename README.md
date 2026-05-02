
# RIS Neural Network–Assisted Channel Estimation & Active Element Placement (MATLAB)


## Key Features
- MLP-based channel estimation (NN vs LS-DC)
- RIS phase shift optimization for beamforming
- Exhaustive 2×2 placement analysis on 4×4 RIS
- Adaptive active element selection
- Hardware efficiency evaluation
- GPU-accelerated simulation support
- Reproducible plots and results

---

## Project Structure
AIML_elementplacement/

- MainSimulationV5GPU.m              -> MAIN simulation script (use this first)
- code1_all_2x2_positions_(1).m     -> Exhaustive placement analysis
- code4_ris_phase_shifts_center_layout_new.m -> Phase optimization (center)
- code5_adaptive_layout_selection.m -> Adaptive placement
- fig5_placement_comparison.m       -> Main comparison plots
- fig6_hardware_efficiency.m        -> Hardware efficiency plots
- generate_channel.m                -> Channel model
- compute_nmse.m                    -> NMSE calculation
- dynamic_element_selection.m       -> Selection logic
- get_active_indices.m              -> Index mapping
- checkpoints/                      -> Saved neural network models
- figures/                          -> Output results

---

## Requirements
- MATLAB (R2021a or later recommended)
- Deep Learning Toolbox
- Parallel Computing Toolbox (for GPU execution, optional)

---

## How to Run (IMPORTANT)

### Step 1: Open MATLAB and Set Directory
```matlab
cd('path_to/AIML_elementplacement')
````

---

### Step 2: Run Main Simulation (PRIMARY ENTRY POINT)

This runs the complete pipeline including channel estimation and evaluation:

```matlab
run('MainSimulationV5GPU.m')
```

---

### Step 3: Placement Analysis (Detailed Study)

```matlab
run('code1_all_2x2_positions_(1).m')
```

---

### Step 4: Generate Main Results (Plots)

```matlab
run('fig5_placement_comparison.m')
```

---

### Step 5: RIS Phase Optimization (Center Case)

```matlab
run('code4_ris_phase_shifts_center_layout_new.m')
```

---

### Step 6: Adaptive Placement (Optional)

```matlab
run('code5_adaptive_layout_selection.m')
```

---

### Step 7: Hardware Efficiency Analysis

```matlab
run('fig6_hardware_efficiency.m')
```

---

## Outputs

All generated outputs are stored in:
figures/

Includes:

* NMSE vs SNR
* Beamforming gain vs SNR
* Achievable rate vs SNR
* Placement comparison plots
* Hardware efficiency graphs

---

## Key Results

* Neural network significantly reduces NMSE compared to LS-DC
* Central placement of active elements gives best performance
* Edge and corner placements show reduced accuracy
* Improved estimation leads to better RIS phase alignment and higher gain
* GPU execution accelerates simulation time
* Trade-off exists between performance and hardware complexity

---

## Notes

* Pretrained neural network models are stored in the checkpoints folder
* Do not change file structure (scripts are interdependent)
* GPU is optional but recommended for faster execution
* Execution time depends on SNR range and simulation parameters

---

## Future Work

* Multi-user RIS systems
* Larger RIS configurations (8×8, 16×16)
* Real-time adaptive learning
* Hardware implementation
