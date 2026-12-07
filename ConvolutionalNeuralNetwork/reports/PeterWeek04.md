# WEEK 4 TECHNICAL PROGRESS REPORT
## Implementation of Backpropagation for the Fully Connected Layer

**Name:** Kweyamba Peter  
**Group Role:** Member 2 – Operations Lead  
**Assigned Task:** Fully Connected Layer Gradients (`dL/dW`, `dL/db`, `dL/dx`)  
**Reviewer:** Frank  
**Peer Review Responsibility:** Jeremy – Unflatten Gradient Routing  

---

## 1. Introduction and Assigned Objective

Training a neural network requires determining how changes in its weights and biases affect the calculated loss. This process is achieved through **backpropagation**, which applies the chain rule of differentiation to calculate gradients throughout the network.

Following the implementation of the fully connected layer's forward propagation in Week 3, my Week 4 assignment was to implement its backward propagation.

The main objective was to calculate:

- **Weight gradients (`dL/dW`):** Determine how the loss changes with respect to each weight.
- **Bias gradients (`dL/db`):** Determine how the loss changes with respect to each bias.
- **Input gradients (`dL/dx`):** Determine how the loss changes with respect to the layer's input, allowing gradients to propagate to preceding layers.

These gradients provide the information required by the optimizer to update the network's parameters and improve its predictions.

## 2. Implementation and Deliverables

I extended the Week 3 fully connected layer implementation by introducing a trainable version that supports backward propagation and parameter updates.

The following files were developed:

| File | Description |
|---|---|
| `include/fully_connected_trainable.hpp` | Header implementing the `FullyConnectedTrainable` class and backward propagation. |
| `tests/test_fully_connected_trainable.cpp` | Tests covering gradient calculations, numerical verification, and error handling. |
| `examples/fully_connected_training_demo.cpp` | Demonstration of a fully connected layer learning through repeated training steps. |
| `scripts/release_check.sh` | Release validation script for checking project builds, tests, and repository standards. |

The new implementation builds on the existing `FullyConnected` class rather than modifying the original forward propagation implementation.

## 3. Mathematical Foundation: Backpropagation

### 3.1 Forward propagation

The fully connected layer computes its output using:

$$
z = Wx+b
$$

Where:

- \(x\) is the input vector.
- \(W\) is the weight matrix.
- \(b\) is the bias vector.
- \(z\) is the output vector before activation.

During backpropagation, the layer receives an upstream gradient, represented by:

$$
\delta = \frac{\partial L}{\partial z}
$$

This represents how the loss \(L\) changes with respect to the output \(z\).

Using the chain rule, the layer calculates three gradients.

### 3.2 Weight gradient

The gradient of the loss with respect to the weights is:

$$
\frac{\partial L}{\partial W}=\delta x^T
$$

For a batch containing \(N\) samples:

$$
\frac{\partial L}{\partial W}
=
\sum_{n=1}^{N}\delta_n x_n^T
$$

Each weight gradient is obtained by multiplying the corresponding input value by its upstream gradient and summing across the batch.

### 3.3 Bias gradient

The bias gradient is calculated by summing the upstream gradients across all samples:

$$
\frac{\partial L}{\partial b}
=
\sum_{n=1}^{N}\delta_n
$$

This is because each bias contributes directly to the corresponding output, independently of the input values.

### 3.4 Input gradient

The gradient passed to the preceding layer is:

$$
\frac{\partial L}{\partial x}=W^T\delta
$$

For each sample:

$$
dx_n=W^T\delta_n
$$

This allows the preceding layer to receive the gradient required for its own backward propagation.

### 3.5 Batch gradient scaling decision

An important implementation decision was made concerning batch averaging.

I did not divide the gradients by the batch size \(N\) inside the fully connected layer's backward pass.

The reason is that if the loss function calculates the mean loss across the batch, its derivative already contains the factor:

$$
\frac{1}{N}
$$

Applying another division inside the fully connected layer would result in incorrect gradient scaling.

Therefore, the implementation relies on the loss function to handle batch averaging. This decision must remain consistent with Frank's loss-gradient implementation.

### 3.6 Numerical gradient verification

To verify the correctness of the analytical gradients, I used the **central difference method**.

For a parameter \(\theta\), its numerical gradient is approximated by:

$$
\frac{\partial L}{\partial \theta}
\approx
\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}
{2\epsilon}
$$

Where:

- \(\theta\) represents a weight, bias, or input value.
- \(\epsilon\) is a small perturbation.
- \(L\) is the calculated loss.

The numerical gradients were compared against the analytical gradients produced by the backward pass.

The results matched within the numerical tolerance used by the tests, providing evidence that the gradient calculations were correct.

## 4. Class Design and Object-Oriented Programming

### 4.1 FullyConnectedTrainable class

I implemented a new class named `FullyConnectedTrainable`, which inherits from the Week 3 `FullyConnected` class.

Its main responsibility is to extend the original fully connected layer with training capabilities.

The new class introduces:

- Weight gradient storage (`grad_weights_`).
- Bias gradient storage (`grad_bias_`).
- Backward propagation functionality.
- Gradient access through read-only getters.
- Controlled parameter updates through `applyUpdate()`.
- Gradient resetting through `zeroGrad()`.

### 4.2 Encapsulation

Encapsulation was applied by keeping the gradient variables private.

The gradient members:

```cpp
grad_weights_
grad_bias_
```

cannot be modified directly by external code.

Instead, other parts of the program access them through constant getters. Their values are updated through controlled operations such as `backward()` and `zeroGrad()`.

Parameter updates are also controlled through `applyUpdate()`. This function validates parameter sizes and checks for invalid numerical values, such as NaN, before applying changes.

Since the base class keeps its weights private, the derived class cannot access them directly. It uses the public `setWeights()` interface when updating the inherited parameters.

This approach protects the internal state of the layer and reduces the possibility of accidental modification.

### 4.3 Inheritance

I used **public inheritance**:

```cpp
class FullyConnectedTrainable : public FullyConnected
```

This represents an *is-a* relationship: a trainable fully connected layer is a fully connected layer with additional training functionality.

The derived class inherits the public functionality of the Week 3 implementation, including:

- `forward()`
- `infer()`
- Cache management functions.
- Parameter access functions.

It then introduces the additional backward propagation and gradient update functionality.

This approach promotes code reuse and avoids unnecessary duplication of the original forward propagation implementation.

### 4.4 Polymorphism

Polymorphism was considered in relation to both compile-time and runtime polymorphism.

**Compile-time polymorphism**

The wider project uses compile-time polymorphism through function overloading and templates.

For example, the `Stride` structure provides different constructors, while the `forEachWindow` function uses templates to accept different callable objects.

These examples belong to other parts of the project rather than the `FullyConnectedTrainable` class itself.

**Runtime polymorphism**

Runtime polymorphism was not implemented in this class. Its functions are not declared `virtual`.

Although a `FullyConnectedTrainable` object can be passed to a function accepting a `FullyConnected&`, this does not automatically introduce runtime polymorphism.

I avoided introducing virtual functions because the original base class was not designed as a polymorphic base class and does not have a virtual destructor.

Consequently, a derived object must not be deleted through a pointer to the base class.

## 5. Testing and Verification

I developed `tests/test_fully_connected_trainable.cpp` to verify the correctness and reliability of the implementation.

The tests cover the following areas:

| Test Area | Purpose |
|---|---|
| Hand-calculated example | Checks whether the computed gradients agree with manually calculated results. |
| Numerical gradient checking | Compares analytical gradients with central difference approximations. |
| Weight gradients | Verifies the correctness of `dL/dW`. |
| Bias gradients | Verifies the correctness of `dL/db`. |
| Input gradients | Verifies the correctness of `dL/dx`. |
| Error handling | Checks wrong dimensions, NaN values, and backward propagation before forward propagation. |
| Batch gradient accumulation | Checks that gradients are correctly summed across batch samples. |
| Training behaviour | Checks whether repeated training steps reduce the loss. |

### 5.1 Training demonstration

The training demonstration showed that the fully connected layer could learn from a small dataset.

The recorded loss changed as follows:

| Training Stage | Loss |
|---|---:|
| Initial loss | 0.6694 |
| Final loss after 30 epochs | 0.0180 |

The demonstration also reported that all eight training points were classified correctly.

This provides evidence that the forward pass, backward pass, and parameter update process worked together successfully in the demonstration.

## 6. Release Validation and Risk Management

As Operations Lead, I also worked on validating the project before release.

I developed `scripts/release_check.sh` to automate several quality checks.

The script checks:

1. **Official build:** Confirms that the project builds successfully without compiler warnings.
2. **Standalone header compilation:** Checks that headers can compile independently without depending on accidental include order.
3. **Header coding standards:** Checks that `using namespace std;` is not used inside header files.
4. **Automated tests:** Builds and runs the project's test suite.
5. **Repository standards:** Checks that the README exists, build files are not tracked, and the Git working tree is clean.

### 6.1 Identified risks and mitigation

| Risk | Potential Effect | Required Action |
|---|---|---|
| Loss scaling mismatch | Gradients may be too small if batch averaging is applied twice. | Confirm that Frank's loss gradient already includes the \(1/N\) factor. |
| Optimizer integration | Parameters may not be updated using the correct gradients. | Coordinate with Evarista to use `gradWeights()` and `applyUpdate()`. |
| Shape mismatch | Flattened and unflattened gradients may have incompatible dimensions. | Coordinate with Jeremy and Frank to verify shape consistency. |
| Invalid numerical values | NaN or invalid parameters could affect training. | Validate parameter updates before modifying weights and biases. |

## 7. Peer Review: Jeremy's Unflatten Gradient Routing

I also reviewed Jeremy's implementation of unflatten gradient routing.

The purpose of this component is to convert the gradient from the flattened representation back into the original four-dimensional tensor shape.

My review focused on:

- Whether gradients are restored to the correct original tensor dimensions.
- Whether the index mapping matches the flatten operation.
- Whether incorrect input sizes are rejected.
- Whether the resulting tensor is compatible with the input gradient (`dx`) from my fully connected layer.

**Review outcome:** [Insert the actual result: Approved / Changes Requested]

This review is important because an incorrect gradient mapping would affect backpropagation through the preceding convolutional and pooling layers.

## 8. Limitations

Despite the successful implementation and testing, some limitations remain:

1. **Forward-pass dependency:** `backward()` requires a valid cached input from a preceding `forward()` call on the same batch.
2. **Gradient replacement:** The current implementation replaces stored gradients rather than accumulating them across separate backward calls.
3. **Computational efficiency:** The implementation uses ordinary loops, which may become inefficient for very large fully connected layers.
4. **Base-class destruction:** The base class does not have a virtual destructor. Therefore, a `FullyConnectedTrainable` object must not be deleted through a `FullyConnected` pointer.
5. **Loss scaling dependency:** Correct gradient scaling depends on the loss function and fully connected layer following the same batch-averaging convention.

## 9. Conclusion

During Week 4, I successfully extended the fully connected layer developed in Week 3 by implementing its backward propagation functionality.

The implementation calculates weight gradients, bias gradients, and input gradients using the chain rule. I also introduced numerical gradient verification to compare the analytical results with numerical approximations.

The `FullyConnectedTrainable` class demonstrates the application of encapsulation and inheritance while maintaining the original forward propagation functionality.

Testing and the training demonstration provided evidence that the layer can calculate gradients and update its parameters to reduce loss.

In addition to the implementation, I contributed to project quality assurance through the release validation script and peer review of Jeremy's unflatten gradient routing.

The next stage is to integrate the fully connected layer's gradients with the optimizer, loss function, and preceding network layers to support complete end-to-end CNN training.

## References

1. I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. MIT Press, 2016.
2. D. E. Rumelhart, G. E. Hinton, and R. J. Williams, "Learning representations by back-propagating errors," *Nature*, vol. 323, pp. 533–536, 1986.
3. C. M. Bishop, *Pattern Recognition and Machine Learning*. Springer, 2006.
4. B. Stroustrup, *The C++ Programming Language*, 4th ed. Addison-Wesley, 2013.
5. S. B. Lippman, J. Lajoie, and B. E. Moo, *C++ Primer*, 5th ed. Addison-Wesley, 2013.