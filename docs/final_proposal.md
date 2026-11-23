### **Hypothesis**

An offline quantum teacher lets a classical model reach the same accuracy as a classical teacher using fewer human labels.

### **Method**

Extract 2D (x, y) hand landmarks with MediaPipe from 12 videos. Use 10 for training and 2 for testing, where each video has a uniquely different set of hand movements, especially the test videos. Keep MediaPipe labels for a small set of training frames and hide the rest. Quantum and classical teachers each generate landmarks for the hidden frames based on how similar they are to the labeled ones. Train the same student model with each teacher, then compare errors on the 2 unseen test videos. The student is a small neural network Multi-Layer Perceptron (MLP) that takes 10 PCA numbers and outputs the 21 (x, y) hand landmarks.

### **Why This Matters**

An AI agent working in the real world collects data it can't make sense of at the moment. If a quantum teacher helps a model learn from that unlabeled data offline, the agent's understanding can improve over time without more human labeling or quantum in the real-time loop. Hand tracking is not the real-world goal here; it is being used as a controlled playground. MediaPipe gives a reliable answer key before trying an offline quantum teacher on harder problems.

### **Frame Selection** 

- **The Setup**: The test will include 5 label budget levels (20, 50, 100, 200, and 500 frames), taking an equal number of random frames from each of the 10 training videos. All other frames have their landmarks hidden. Each level is repeated with 5 random trials, and every teacher gets the exact same picks.  
- **PCA features**: Every frame is compressed to 10 PCA (Principal Component Analysis) numbers. PCA is learned on the 10 training videos only, and those same rules are then used to compress the 2 test videos.  
- **How teachers guess**: The kernel teachers (Quantum & Classical) score the frames without given landmarks (hidden frames) by comparing their PCA numbers to every labeled frame across all 10 videos while ignoring the order of videos. Time-based shortcuts are skipped on purpose because in the real world an AI agent usually saves isolated frames or short confusing moments, not a neat video with a labeled frame sitting right before and after it.   
- **Test sets**: 2 new test videos are kept completely separate from the 10 videos used for training, where we only use them to grade the final student model.

### **Background**

1. Teacher–Student guessing (pseudo-labeling): A student model training on labels predicted by the Teacher model from unlabeled examples.  
2. Similarity (closeness): A score between 0 and 1 when comparing 2 frames (0 \= no match, 1 \= identical).  
3. Kernel: A math method for scoring how similar two items are.  
4. Quantum kernels: A method for scoring how similar two items are using quantum computations by measuring how much their quantum states overlap.  
5. Why offline: Currently running a quantum model live is slow and expensive. Training offline avoids that.

### **Baselines**

- **Entangled quantum teacher**: Links the inputs in pairs inside the quantum circuit where combinations of features interact when scoring for similarity.  
- **Unentangled quantum teacher**: Quantum circuit computation without any quantum entanglement, behaving like classical math. This acts as a control to test whether entanglement actually helps.  
- **Classical** **RBF (Radial Basis Function) teacher**: Measures how close a hidden frame is to every labeled frame using standard distance, then blends their landmarks (closer matches count more) to guess the hidden landmarks.  
- **No teacher**: Trains the student only on the small set of real labels. This checks if guessed labels help at all.  
- **100% real labels (ceiling)**: Trains the student on all real MediaPipe labels from the 10 training videos to show the highest score possible with 10 PCA numbers.  
- **Fairness rule**: Every teacher's settings will be tuned using the same method on the labeled training frames only, so no teacher wins just because another was left on bad defaults.

### **Evaluation**

- **Success criterion**: The hypothesis is supported if the entangled quantum teacher matches or beats the classical RBF teacher's error at a smaller label budget across most of the 5 trials.  
- **Main score (student test error)**: Comparing the average distance between the student's predicted landmarks (x, y) and MediaPipe’s landmarks on the 2 test videos where lower (closer to MediaPipe) is better. Each test video will be reported separately as well, so one easy or hard gesture doesn't hide the real result.  
- **Teacher check (sanity check)**: Measuring how accurately each teacher guesses on the hidden training frames before the student trains. This can indicate whether a bad score came from the teacher or from the student model.    
- **Main chart**: Plot labeled frames (20 to 500\) on the x-axis vs. test error on the y-axis. One line per teacher, showing the average and spread across the 5 random trials.  
- **Simulator vs. IBM hardware**: Run a 10-qubit check on a small subset of 20 frames (up to a few hundred frame pairs, batched to fit within IBM's free 10-minute monthly QPU limit) and compare the noisy hardware similarity scores directly against the clean simulator scores to see how much hardware noise hurts accuracy.

### **Limitations & Scope**

- Small dataset: 12 videos is a small playground, meant as a first check rather than a final verdict on quantum ML.  
- PCA compression: Compressing a frame with thousands of pixels down to 10 numbers throws away a lot of detail. Classical and quantum teachers share this same handicap.  
- IBM hardware limits: Real quantum hardware has noise and queue limits, so full trials run on a simulator and a smaller check runs on IBM hardware.  
- Any result is useful: Even if the classical teacher ties or wins, showing where and why (for example, quantum similarity scores flattening out or hardware noise) is still a real, publishable finding.

