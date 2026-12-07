# WEEK 3 TECHNICAL PROGRESS REPORT

## Implementation of the Fully Connected Layer – Forward Propagation

**Name:** Kweyamba Peter  
**Group Role:** Member 2 – Operations Lead  
**Assigned Task:** Implementation of the Fully Connected Layer and Forward Pass (`z = Wx + b`)  
**Reviewer:** Frank  
**Peer Review Responsibility:** Reviewing Jeremy's implementation of Weight and Bias Initialization  

---

## 1. Objective

Following the convolution and pooling operations, an input image is represented by a set of extracted feature maps. These feature maps are subsequently flattened into a one-dimensional feature vector, which serves as the input to the fully connected layer.

The primary objective of this task was to design and implement a fully connected layer that transforms the extracted features into output scores corresponding to the different classification categories.

The implementation focuses on the forward propagation operation, mathematically expressed as:

$$
z = Wx+b
$$

Where:

- $z$ represents the output score vector.
- $W$ represents the weight matrix.
- $x$ represents the input feature vector.
- $b$ represents the bias vector.

The layer was designed to integrate with the existing CNN architecture while supporting both training and inference operations.

## 2. Deliverables

The following files were developed or updated during the implementation:

| File | Description |
|---|---|
| `include/fully_connected.hpp` | Header-only implementation of the `FullyConnected` class. |
| `tests/test_fully_connected.cpp` | Unit tests for validating the layer's functionality and correctness. |
| `examples/fully_connected_demo.cpp` | Demonstration program illustrating the use of the fully connected layer. |
| `scripts/check_build.sh` | Updated build and testing script for verifying the implementation. |

## 3. Mathematical Foundation

### 3.1 Forward Propagation

A fully connected layer calculates each output by multiplying the input features by their corresponding weights, summing the resulting products, and adding a bias.

For a batch of images, the operation is expressed as:

$$
z_{n,o}=b_o+\sum_{i=0}^{I-1}W_{o,i}x_{n,i}
$$

Where:

- $z_{n,o}$ is the output score for output neuron $o$ and input sample $n$.
- $W_{o,i}$ is the weight connecting input feature $i$ to output neuron $o$.
- $x_{n,i}$ is input feature $i$ of sample $n$.
- $b_o$ is the bias associated with output neuron $o$.
- $I$ is the total number of input features.

In matrix form, the batch operation is:

$$
Z=XW^T+b
$$

This is equivalent to the individual computation $z=Wx+b$, with the batch-oriented implementation using row-major input samples.

### 3.2 Worked Example

Consider the following parameters:

$$
W=
\begin{bmatrix}
1&2&3\\
4&5&6
\end{bmatrix}
$$

$$
b=
\begin{bmatrix}
0.5\\
-1
\end{bmatrix},
\qquad
x=
\begin{bmatrix}
1\\
0\\
-1
\end{bmatrix}
$$

Applying the forward propagation equation:

$$
z=Wx+b
$$

**First output neuron:**

$$
z_0=(1\times1)+(2\times0)+(3\times-1)+0.5
$$

$$
z_0=1+0-3+0.5
$$

$$
\boxed{z_0=-1.5}
$$

**Second output neuron:**

$$
z_1=(4\times1)+(5\times0)+(6\times-1)-1
$$

$$
z_1=4+0-6-1
$$

$$
\boxed{z_1=-3}
$$

Therefore, the resulting output vector is:

$$
\boxed{
z=
\begin{bmatrix}
-1.5\\
-3
\end{bmatrix}
}
$$

This example demonstrates how the fully connected layer transforms input features into output scores.

### 3.3 Application in Convolutional Neural Networks

Fully connected layers are commonly used in CNN architectures to perform classification using features extracted by convolutional layers.

Examples include:

- **LeNet-5:** Uses fully connected layers in its classification stage.
- **AlexNet:** Uses fully connected layers after its convolutional feature extraction stages.

### 3.4 Parameter Count and Computational Complexity

For a fully connected layer with $I$ input features and $O$ output neurons, the total number of trainable parameters is:

$$
P=(I\times O)+O
$$

The first term represents the weights, while the second represents the biases.

For example, a layer with 400 input features and 120 output neurons contains:

$$
P=(400\times120)+120
$$

$$
P=48,000+120
$$

$$
\boxed{P=48,120\text{ parameters}}
$$

For a batch containing $N$ samples, the computational complexity is approximately:

$$
O(N\times I\times O)
$$

This represents the computational cost of the matrix multiplication during forward propagation.

### 3.5 Weight and Bias Initialization

The performance of a neural network is influenced by how its weights are initialized. Initializing all weights to identical values can prevent neurons from learning different features effectively.

Two commonly used initialization techniques are:

**Xavier (Glorot) Initialization**

$$
\operatorname{Var}(W)=\frac{2}{fan_{in}+fan_{out}}
$$

This method is commonly associated with activation functions such as sigmoid and tanh.

**He Initialization**

$$
\operatorname{Var}(W)=\frac{2}{fan_{in}}
$$

This method is particularly suitable for networks using the ReLU activation function.

The weight and bias initialization module developed by Jeremy generates the initial parameters. The fully connected layer receives these parameters through the `setWeights()` and `setBias()` methods.

The backward propagation stage, scheduled for Week 4, will use the chain rule to calculate gradients. For this reason, the current implementation also stores the input used during forward propagation.

## 4. Class Design and Implementation

### 4.1 Class Created

The implementation introduced the following class:

```cpp
class FullyConnected
```

The class encapsulates the parameters, dimensions, cached input and operations required by the fully connected layer.

### 4.2 Justification for Using a Class

A class was selected because the fully connected layer maintains internal state that must remain consistent throughout its operation.

For example:

- The weight vector must contain exactly $I\times O$ elements.
- The bias vector must contain exactly $O$ elements.
- The cached input must preserve a copy of the original input used during forward propagation.

Using a class allows these properties to be managed and protected through controlled access to the layer's data.

This differs from earlier implementations that used standalone functions, where preserving internal state was not necessary.

### 4.3 Class Data Members

The class contains the following private data members:

| Data Member | Description |
|---|---|
| `in_features_` | Stores the number of input features. |
| `out_features_` | Stores the number of output neurons. |
| `weights_` | Stores the weights in a row-major `vector<double>` representation with dimensions `{out, in}`. |
| `bias_` | Stores the bias values for the output neurons. |
| `cached_input_` | Stores a copy of the most recent training input for use during backpropagation. |

All data members are private to protect the internal state of the class.

### 4.4 Class Member Functions

The following functions provide the public interface and internal functionality of the class.

| Function | Purpose | Access |
|---|---|---|
| `FullyConnected(in, out)` | Constructs the layer with the specified dimensions and zero-initialized parameters. | Public |
| `forward(input)` | Computes the forward pass and caches the input for training. | Public |
| `infer(input)` | Computes the output without modifying the cached input. | Public, `const` |
| `setWeights()` | Replaces the weight values after validating the supplied parameters. | Public |
| `setBias()` | Replaces the bias values after validation. | Public |
| `weights()` | Provides read-only access to the weight vector. | Public, `const` |
| `bias()` | Provides read-only access to the bias vector. | Public, `const` |
| `weight(o, i)` | Retrieves an individual weight value. | Public, `const` |
| `inFeatures()` | Returns the number of input features. | Public, `const` |
| `outFeatures()` | Returns the number of output neurons. | Public, `const` |
| `parameterCount()` | Returns the total number of trainable parameters. | Public, `const` |
| `hasCachedInput()` | Checks whether a training input has been cached. | Public, `const` |
| `cachedInput()` | Provides access to the cached input. | Public, `const` |
| `clearCache()` | Clears the stored input. | Public |
| `compute(input)` | Performs the core $Wx+b$ computation used by `forward()` and `infer()`. | Private |

### 4.5 Encapsulation and Access Control

The implementation applies the object-oriented programming principle of encapsulation by keeping the internal data members private while exposing only the necessary operations through public member functions.

This design provides several advantages:

1. **Data protection:** External code cannot directly resize the weight or bias vectors, which could otherwise result in invalid memory access or inconsistent dimensions.

2. **Parameter validation:** The `setWeights()` and `setBias()` functions validate the supplied parameter sizes and values before updating the layer.

3. **Failure safety:** Invalid parameter updates leave the existing layer parameters unchanged.

4. **Controlled access:** Getter functions are declared `const`, allowing other parts of the program to inspect the parameters without modifying them.

5. **Code organization:** The `compute()` function remains private because it is an internal helper operation, while `forward()` and `infer()` provide the public interface.

### 4.6 Integration with the CNN Pipeline

The fully connected layer is designed to operate as part of the overall CNN processing pipeline.

Its integration involves the following components:

1. **Frank – Flattening:** Supplies the flattened feature vector generated from the convolutional and pooling stages.

2. **Jeremy – Weight and Bias Initialization:** Generates the initial weight and bias values supplied to the fully connected layer.

3. **Kweyamba Peter – Fully Connected Layer:** Computes the output scores using the forward propagation equation $z=Wx+b$.

4. **Agatha – Softmax:** Receives the output scores and converts them into class probabilities.

5. **Edrine – CNN Pipeline:** Integrates the layer into the overall architecture, calling `forward()` during training and `infer()` during testing.

6. **Week 4 – Backpropagation:** Uses the cached input and layer parameters to calculate gradients and support parameter updates.

### 4.7 Additional Design Decisions

#### Input Tensor Compatibility

The implementation accepts a four-dimensional input tensor provided that the product of its channel, height and width dimensions equals the expected number of input features:

$$
C\times H\times W=I
$$

This makes the layer compatible with different feature-map dimensions, provided they produce the expected total number of features.

The output tensor has the shape:

```text
{N, O, 1, 1}
```

Where:

- $N$ represents the batch size.
- $O$ represents the number of output neurons.

#### Separation of Training and Inference

The `forward()` and `infer()` functions are implemented separately.

- `forward()` computes the output and stores the input for future gradient calculations.
- `infer()` computes the output without modifying the layer's internal cached state.

This separation prevents inference operations from unintentionally changing information required during training.

#### Use of `std::optional<Tensor>`

The cached input is stored using:

```cpp
std::optional<Tensor>
```

This is because the `Tensor` class does not have a default constructor.

Using `std::optional` allows the implementation to represent two possible states: an input is available, or no input has been cached.

It also makes the cache-management logic clearer and avoids requiring an artificial default tensor.

## 5. Integration with the CNN Architecture

The fully connected layer operates within the following processing pipeline:

```text
Input Image
     |
     v
Convolutional Layers
     |
     v
Pooling Layers
     |
     v
Flattening
     |
     v
Fully Connected Layer
     |
     v
Softmax
     |
     v
Classification Output
```

The layer receives flattened features, uses initialized weights and biases, and produces scores for the Softmax layer.

## 6. Limitations and Future Improvements

Although the forward propagation functionality has been implemented, some limitations remain:

1. **Zero Initialization:** The layer initially creates zero-valued weights and biases. A separate initialization module must populate them before meaningful training can take place.

2. **Backward Propagation Not Yet Implemented:** The current implementation supports forward propagation only. Gradient calculations and parameter updates will be introduced in Week 4.

3. **Computational Efficiency:** The current implementation uses straightforward nested loops to perform matrix multiplication. Although suitable for the current project requirements, this approach may become inefficient for larger networks and datasets.

4. **Dependence on External Initialization:** The layer relies on the separate weight and bias initialization module to provide suitable initial parameters.

Future improvements will focus on implementing backward propagation, improving computational efficiency and integrating the layer fully into the CNN training pipeline.

## 7. Conclusion

The Week 3 task successfully established the design and implementation of the fully connected layer responsible for transforming extracted image features into classification scores.

The `FullyConnected` class provides a structured implementation of the forward propagation operation $z=Wx+b$, with support for parameter validation, controlled data access, input caching and separate training and inference operations.

The implementation is designed to integrate with the other components of the CNN architecture, particularly the flattening, weight initialization, softmax and training pipeline modules.

The completed work provides the foundation for the next development stage, which will involve implementing backward propagation, calculating gradients and updating weights and biases during training.

## References

[1] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016, Chapters 6 and 9, Section 8.4.

[2] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.

[3] X. Glorot and Y. Bengio, "Understanding the difficulty of training deep feedforward neural networks," in *Proceedings of the 13th International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR, vol. 9, 2010, pp. 249–256.

[4] K. He, X. Zhang, S. Ren, and J. Sun, "Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification," in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2015, pp. 1026–1034.