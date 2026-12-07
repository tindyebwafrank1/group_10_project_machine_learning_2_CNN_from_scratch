# Convolutional Neural Network (CNN) From Scratch in C++

<p align="center">
  <strong>Group 10 | Machine Learning 2 (ML2)</strong>
</p>

<p align="center">
  A modular Convolutional Neural Network implementation built from the ground up using standard C++17.
</p>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Project Motivation](#2-project-motivation)
3. [Project Objectives](#3-project-objectives)
4. [CNN Architecture](#4-cnn-architecture)
5. [Core Features](#5-core-features)
6. [Technical Implementation](#6-technical-implementation)
7. [Project Structure](#7-project-structure)
8. [Requirements and Installation](#8-requirements-and-installation)
9. [Building the Project](#9-building-the-project)
10. [Running the Demonstrations](#10-running-the-demonstrations)
11. [Testing and Validation](#11-testing-and-validation)
12. [Challenges and Solutions](#12-challenges-and-solutions)
13. [Team Contributions](#13-team-contributions)
14. [Future Improvements](#14-future-improvements)
15. [License](#15-license)
16. [Acknowledgements](#16-acknowledgements)

---

## 1. Overview

This project presents the design and implementation of a **Convolutional Neural Network (CNN) from scratch using C++17**, without depending on external machine-learning frameworks such as TensorFlow or PyTorch.

The implementation focuses on the fundamental mathematical and computational operations that enable a neural network to process data, extract features, make predictions, calculate errors, and improve through training.

The team developed a modular C++ library named `cnn_lib`, implementing essential CNN components such as tensor operations, convolution, pooling, activation functions, fully connected layers, backpropagation, and optimization.

The project demonstrates how the internal mechanisms of a neural network can be implemented using core C++ programming concepts, mathematical principles, and structured software engineering practices.

**Project highlights:**

- CNN operations implemented using standard C++17.
- No external machine-learning framework required.
- Modular and reusable library architecture.
- Manual implementation of forward and backward propagation.
- Tensor operations using contiguous memory storage.
- Automated testing through CMake and CTest.
- Demonstration applications for individual components and training.

---

## 2. Project Motivation

Modern machine-learning frameworks provide convenient abstractions that allow developers to construct and train neural networks without implementing every mathematical operation themselves.

However, these abstractions can hide important details, including:

- How image data is represented and stored in memory.
- How convolution extracts spatial features.
- How pooling reduces feature-map dimensions.
- How weights and biases influence predictions.
- How gradients are calculated through backpropagation.
- How optimization algorithms update network parameters.

The motivation behind this project was to move beyond using existing frameworks and understand these mechanisms by implementing them directly.

By developing a CNN from scratch, the team gained practical experience in numerical computation, memory management, object-oriented programming, mathematical modelling, and machine-learning architecture.

---

## 3. Project Objectives

The project was guided by the following objectives:

### 3.1 Architectural Integrity

Develop a modular and reusable C++ static library named `cnn_lib`, with a clear separation between public interfaces, internal implementations, testing, and demonstration applications.

### 3.2 First-Principles Implementation

Implement fundamental CNN operations using C++ and mathematical formulations rather than relying on external machine-learning libraries.

### 3.3 Efficient Memory Management

Represent multidimensional data using contiguous memory allocation to support predictable indexing and efficient tensor operations.

### 3.4 Neural Network Training

Implement the fundamental training mechanisms, including:

- Forward propagation.
- Loss calculation.
- Backpropagation.
- Gradient calculation.
- Parameter updates using Stochastic Gradient Descent (SGD).

### 3.5 Software Engineering Practices

Apply modular programming, encapsulation, reusable interfaces, error handling, and automated testing.

### 3.6 Mathematical Validation

Verify the correctness of individual operations through hand-calculated examples, numerical gradient checks, boundary-condition tests, and automated test execution.

---

## 4. CNN Architecture

A Convolutional Neural Network processes input images through a sequence of operations that progressively extract useful features and generate predictions.

The general processing pipeline implemented by the project is:

```text
          INPUT IMAGE
               |
               v
       IMAGE PREPROCESSING
               |
               v
       CONVOLUTION LAYER
               |
               v
       ACTIVATION FUNCTION
               |
               v
          POOLING
               |
               v
       FEATURE EXTRACTION
               |
               v
           FLATTEN
               |
               v
     FULLY CONNECTED LAYER
               |
               v
            SOFTMAX
               |
               v
       CLASS PREDICTION
```

During training, the network uses the calculated loss to propagate gradients backward and update its trainable parameters.

### 4.1 Image Preprocessing

Before an image is passed into the network, it must be prepared in a consistent format.

The preprocessing operations include:

- Image loading.
- Image resizing.
- Channel handling.
- Pixel normalization.

Normalization helps bring pixel values into a consistent numerical range, making them more suitable for neural network computation.

### 4.2 Convolution

Convolution applies learnable filters to an input image or feature map to extract spatial patterns.

These patterns may represent edges, textures, shapes, and other visual features.

A simplified two-dimensional convolution operation is:

$$
Y(i,j)=
\sum_{m=0}^{K_h-1}
\sum_{n=0}^{K_w-1}
X(i+m,j+n)K(m,n)
$$

Where:

- \(X\) is the input feature map.
- \(K\) is the convolution filter.
- \(K_h\) and \(K_w\) are the filter dimensions.
- \(Y\) is the resulting feature map.

The implementation supports spatial parameters such as padding and stride.

### 4.3 Activation Functions

Activation functions introduce non-linearity into the network, enabling it to learn complex relationships in the input data.

The project includes implementations of:

- ReLU.
- Sigmoid.
- Tanh.
- Softmax.

For example, the ReLU activation function is:

$$
f(x)=\max(0,x)
$$

### 4.4 Pooling

Pooling reduces the spatial dimensions of feature maps while retaining important information.

The project implements:

- Max Pooling.
- Average Pooling.

Max pooling selects the maximum value within a pooling window, while average pooling calculates the mean.

### 4.5 Flattening

The flattening operation converts multidimensional feature maps into a one-dimensional feature representation.

This allows extracted image features to be passed into the fully connected layer.

### 4.6 Fully Connected Layer

The fully connected layer combines extracted features to produce output scores.

Its forward propagation is represented by:

$$
z=Wx+b
$$

Where:

- \(x\) is the input feature vector.
- \(W\) is the weight matrix.
- \(b\) is the bias vector.
- \(z\) is the output vector.

### 4.7 Prediction

Softmax converts output scores into normalized class probabilities:

$$
P(y=i)=
\frac{e^{z_i}}
{\sum_{j=1}^{C}e^{z_j}}
$$

Where \(C\) is the number of output classes.

The class with the highest predicted probability is selected as the model's prediction.

---

## 5. Core Features

The library provides reusable implementations of the fundamental operations required to construct and train a CNN.

| Component | Description |
|---|---|
| Tensor Operations | Multidimensional tensor representation, contiguous memory storage, indexing, and numerical operations. |
| Image Processing | Image loading, resizing, channel handling, and normalization. |
| 2D Convolution | Spatial feature extraction, multi-channel convolution, padding, and stride handling. |
| Pooling | Max Pooling and Average Pooling operations. |
| Stride Mechanics | Reusable window geometry and spatial subsampling operations. |
| Flattening | Conversion of multidimensional feature maps into feature vectors. |
| Fully Connected Layers | Weight and bias-based transformations. |
| Activation Functions | ReLU, Sigmoid, Tanh, and Softmax. |
| Loss Functions | Cross-Entropy loss and associated gradient calculations. |
| Backpropagation | Gradient calculations for trainable network components. |
| Optimization | Stochastic Gradient Descent parameter updates. |
| Evaluation | Prediction and model evaluation metrics. |

---

## 6. Technical Implementation

The project uses standard C++17 features and mathematical formulations to implement its core operations.

### 6.1 Programming Language and Build System

| Technology | Purpose |
|---|---|
| C++17 | Main implementation language. |
| CMake | Project configuration and build management. |
| GCC / MinGW-w64 | C++ compilation. |
| CTest | Automated test execution. |
| PowerShell | Windows build and execution commands. |
| Git and GitHub | Source-code management and collaboration. |

### 6.2 Tensor Representation

Tensors are stored using a contiguous one-dimensional:

```cpp
std::vector<double>
```

Multidimensional indexing is provided through an overloaded indexing operator:

```cpp
tensor(n, c, h, w);
```

The four dimensions represent:

- \(n\): Batch index.
- \(c\): Channel index.
- \(h\): Height index.
- \(w\): Width index.

For a tensor with dimensions \(N \times C \times H \times W\), a row-major flattened index can be represented as:

$$
I=(((nC+c)H+h)W+w)
$$

This provides a consistent mapping between multidimensional coordinates and contiguous memory.

### 6.3 Stride and Padding

Stride determines how far a convolution or pooling window moves during each operation.

The general output-size equation is:

$$
O=
\left\lfloor
\frac{I-K+2P}{S}
\right\rfloor+1
$$

Where:

- \(I\) is the input dimension.
- \(K\) is the kernel or window dimension.
- \(P\) is the padding.
- \(S\) is the stride.
- \(O\) is the output dimension.

The implementation uses reusable window geometry to maintain consistent coordinate calculations across spatial operations.
### 6.4 Weight and Bias Initialization

Weight initialization is the process of assigning initial values to the weights of a neural network before training begins.

The choice of initial weights is important because it affects how signals and gradients propagate through the network. Poor initialization can cause vanishing or exploding gradients, making training difficult.

The project implements two commonly used initialization techniques: **Xavier Initialization** and **He Initialization**.

#### A. Xavier Initialization (Glorot Initialization)

Xavier initialization is commonly used with activation functions such as Sigmoid and Tanh.

It aims to maintain a relatively consistent variance of activations and gradients across network layers.

The variance is calculated as:

$$
\boxed{\operatorname{Var}(W)=\frac{2}{fan_{in}+fan_{out}}}
$$

Where:

- \(W\) represents the weight values.
- \(fan_{in}\) is the number of input connections to a neuron.
- \(fan_{out}\) is the number of output connections from a neuron.

For a fully connected layer:

- `fan_in` is the number of input features.
- `fan_out` is the number of output features.

#### B. He Initialization

He initialization is particularly suitable for layers that use the ReLU activation function.

It accounts for the fact that ReLU sets negative activations to zero, helping maintain a suitable variance as data passes through the network.

The variance is calculated as:

$$
\boxed{\operatorname{Var}(W)=\frac{2}{fan_{in}}}
$$

Where:

- \(W\) represents the weight values.
- \(fan_{in}\) is the number of input connections to a neuron.

#### C. Example

Consider a fully connected layer with:

$$
fan_{in}=100
$$

$$
fan_{out}=50
$$

Using Xavier initialization:

$$
\operatorname{Var}(W)=\frac{2}{100+50}
$$

$$
\boxed{\operatorname{Var}(W)=0.01333}
$$

Using He initialization:

$$
\operatorname{Var}(W)=\frac{2}{100}
$$

$$
\boxed{\operatorname{Var}(W)=0.02}
$$

These values represent the target variances of the initialized weights, not the individual weight values.

#### D. Importance in the CNN

The initialization methods help the network begin training with appropriately scaled weights.

- **Xavier:** Suitable for Sigmoid and Tanh activation functions.
- **He:** Suitable for ReLU activation functions.

Selecting an appropriate initialization method helps improve training stability and supports effective gradient propagation.

The project uses these techniques as part of its weight initialization implementation.

### 6.5 Fully Connected Layer and Backpropagation

The fully connected layer performs the transformation:

$$
z=Wx+b
$$

During backpropagation, the trainable layer calculates:

**Weight gradient:**

$$
\frac{\partial L}{\partial W}=\delta x^T
$$

**Bias gradient:**

$$
\frac{\partial L}{\partial b}=\delta
$$

**Input gradient:**

$$
\frac{\partial L}{\partial x}=W^T\delta
$$

These gradients allow the network to determine how its parameters contributed to the prediction error.

### 6.6 Encapsulation and Const-Correctness

The project applies encapsulation to protect important internal model data.

For example, the `FullyConnected` class keeps its weights, biases, and dimensions private and provides controlled public interfaces for accessing or updating them.

The implementation also distinguishes between training and inference:

- `forward()` performs computation and maintains the input cache required for backpropagation.
- `infer()` performs inference without modifying the model's internal training state.

The inference operation is marked `const` to support safe read-only model evaluation.

---

## 7. Project Structure

The project follows a modular C++ directory organization.

```text
ConvolutionalNeuralNetwork/
│
├── CMakeLists.txt
│
├── include/
│   ├── tensor.hpp
│   ├── conv2d.hpp
│   ├── pooling.hpp
│   ├── fully_connected.hpp
│   ├── fully_connected_trainable.hpp
│   └── ...
│
├── src/
│   └── ...
│
├── tests/
│   ├── test_fully_connected.cpp
│   ├── test_fully_connected_trainable.cpp
│   ├── test_stride.cpp
│   └── ...
│
├── examples/
│   ├── stride_demo.cpp
│   ├── fully_connected_demo.cpp
│   ├── fully_connected_training_demo.cpp
│   └── ...
│
├── scripts/
│   ├── check_build.sh
│   ├── release_check.sh
│   └── ...
│
├── LICENSE
└── README.md
```

**Note:** This is a representative project structure. Individual filenames may vary depending on the current implementation.

---

## 8. Requirements and Installation

### 8.1 System Requirements

To build and run the project, you need:

- Windows, Linux, or another supported development environment.
- A C++17-compatible compiler.
- CMake 3.15 or later.
- MinGW-w64, GCC, or another compatible C++ toolchain.
- Git (recommended for cloning and managing the repository).

### 8.2 Installing CMake on Windows

CMake can be installed using Windows Package Manager:

```powershell
winget install --id Kitware.CMake --exact --source winget
```

Verify the installation:

```powershell
cmake --version
```

### 8.3 Verify the C++ Compiler

For GCC:

```powershell
g++ --version
```

The compiler must support C++17 and the required standard library features.

---

## 9. Building the Project

### Step 1: Obtain the Project

Clone the repository:

```powershell
git clone https://github.com/tindyebwafrank1/group_10_project_machine_learning_2_CNN_from_scratch.git
```

Navigate to the project directory:

```powershell
cd group_10_project_machine_learning_2_CNN_from_scratch
cd ConvolutionalNeuralNetwork
```

### Step 2: Configure the Project

For Windows using MinGW Makefiles:

```powershell
cmake -S . -B build -G "MinGW Makefiles"
```

### Step 3: Compile the Project

```powershell
cmake --build build
```

The command compiles the configured library, test targets, and demonstration applications.

### Step 4: Run the Tests

```powershell
ctest --test-dir build --output-on-failure
```

The `--output-on-failure` option displays additional details when a test fails.

---

## 10. Running the Demonstrations

The project includes demonstration applications for testing individual components and observing their behaviour.

After a successful build, run the available executables from the project root.

### Stride Demonstration

```powershell
.\build\stride_demo.exe
```

Demonstrates the stride and spatial window operations.

### Fully Connected Training Demonstration

```powershell
.\build\fully_connected_training_demo.exe
```

Demonstrates forward propagation, gradient calculation, parameter updates, and loss reduction during training.

### Dog and Cat Classification Application

Where the classifier executable and its required dataset or image inputs are available:

```powershell
.\build\dog_cat_classifier.exe
```

The application demonstrates the image-classification functionality of the project.

---

## 11. Testing and Validation

Testing is an important part of the project because neural network operations must produce mathematically consistent results.

The project uses a custom C++ unit-testing framework integrated with CMake and CTest.

### 11.1 Testing Strategy

The tests cover several areas:

| Testing Area | Validation |
|---|---|
| Tensor Operations | Allocation, dimensions, and indexing. |
| Convolution | Mathematical correctness and spatial calculations. |
| Pooling | Window operations and index tracking. |
| Stride | Window geometry, output dimensions, and subsampling. |
| Fully Connected Layer | Forward propagation and parameter calculations. |
| Backpropagation | Weight, bias, and input gradients. |
| Numerical Verification | Comparison between analytical and numerical gradients. |
| Error Handling | Invalid dimensions and numerical values. |
| Optimization | Parameter updates and training behaviour. |

### 11.2 Recorded Test Results

The recorded test run produced the following result:

```text
100% tests passed, 0 tests failed out of 33
```

This indicates that all 33 configured tests passed during that test run.

To reproduce the result:

```powershell
ctest --test-dir build --output-on-failure
```

### 11.3 Training Demonstration Results

The fully connected training demonstration used an eight-point dataset.

The recorded loss values were:

| Measurement | Loss |
|---|---:|
| Initial loss | 0.6694 |
| Final loss after 30 epochs | 0.0180 |

The demonstration also reported that all eight training points were classified correctly.

This demonstrates the interaction between forward propagation, backward propagation, and parameter updates in the training example.

---

## 12. Challenges and Solutions

During development and integration, the team encountered several technical challenges.

### 12.1 The Most Vexing Parse

During the integration of the training demonstrations, the compiler interpreted:

```cpp
FullyConnectedTrainable layer(2, classes);
```

as a function declaration rather than an object instantiation.

This is a C++ parsing issue known as the *Most Vexing Parse*.

**Solution:**

Uniform initialization was used:

```cpp
FullyConnectedTrainable layer{2, classes};
```

This makes the intended object construction unambiguous.

### 12.2 API Discrepancies

Some demonstration programs initially relied on a stateful object-oriented API that did not match the functional interfaces provided by certain headers.

**Solution:**

The demonstration programs were adjusted to use explicit gradient accumulation loops where necessary. This allowed gradients from the functional backward operations to be applied to the model parameters.

### 12.3 Windows Security Restrictions

CTest initially produced `BAD_COMMAND` errors because Windows Smart App Control blocked some newly compiled executable files.

**Solution:**

The issue was addressed through Windows security configuration and the use of CMake target-file generator expressions:

```cmake
$<TARGET_FILE:target_name>
```

This ensured that test commands referenced the correct executable paths.

### 12.4 Numerical Gradient Verification

Implementing backpropagation required ensuring that analytical gradients agreed with the expected mathematical derivatives.

**Solution:**

The central difference method was used to approximate numerical gradients and compare them with the gradients calculated by the backward implementation.

This provided an independent method of checking the gradient calculations.

---

## 13. Team Contributions

This project was developed collaboratively by Group 10, with members responsible for different components of the CNN architecture.

| Team Member | Role and Contributions |
|---|---|
| **Frank** | Team Lead; dataset parsing, image loading engine, loss gradients, and Softmax backpropagation. |
| **Kweyamba Peter** | Operations Lead; image preprocessing and normalization, stride mechanics, fully connected forward propagation, and fully connected backward propagation. |
| **Jeremy** | Image representation structures, ReLU activation, Xavier/He weight initialization, and flattening backward routing. |
| **Agatha** | Tensor vector mathematics, Sigmoid/Tanh activations, and Softmax numerical stability. |
| **Mugarura** | Filter initialization, Max Pooling layer and index tracking, and Cross-Entropy loss. |
| **Joan** | 2D convolution sliding-window mathematics, Average Pooling, Argmax prediction logic, and Conv2D backward propagation. |
| **Evarista** | Multi-channel convolution passes, feature extraction block builders, evaluation metrics, and SGD optimizer. |
| **Edrine** | Integration Lead; convolution pipeline integration, Week 1–2 demonstrations, mini-batch training loop, and final application packaging. |

The development process involved collaboration, integration, code reviews, testing, and validation across the different components.

---

## 14. Future Improvements

Although the project implements the fundamental operations required for a CNN, several improvements could extend its functionality and performance.

Potential areas for further development include:

- **Performance Optimization:** Improve computational efficiency for large tensors and network configurations.
- **Parallel Processing:** Explore parallel execution of independent tensor and convolution operations.
- **Expanded Architectures:** Support deeper CNN architectures with additional convolutional and fully connected layers.
- **Dataset Expansion:** Train and evaluate the classifier using larger and more diverse image datasets.
- **Model Persistence:** Introduce model saving and loading for trained weights and biases.
- **Advanced Optimizers:** Implement additional optimization methods such as Momentum, RMSProp, or Adam.
- **Evaluation Improvements:** Expand performance analysis using accuracy, precision, recall, and confusion matrices.
- **Cross-Platform Validation:** Strengthen build and test verification across Windows and Linux environments.

These improvements could make the library more efficient, flexible, and suitable for more complex machine-learning experiments.

---

## 15. License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for the complete license text.

Copyright (c) 2026 Group 10

---

## 16. Acknowledgements

Developed as a collaborative group project for **Machine Learning 2 (ML2)**.

We acknowledge the contributions of every Group 10 member in the design, implementation, testing, documentation, and integration of the project.

The project represents our collective effort to understand and implement the fundamental mechanisms of Convolutional Neural Networks using C++.

---

<p align="center">
  <strong>GROUP 10 | MACHINE LEARNING 2</strong>
  <br>
  Convolutional Neural Network From Scratch in C++
</p>