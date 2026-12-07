# WEEK 2 TECHNICAL PROGRESS REPORT

## Implementation of Stride, Window Geometry and Sub-sampling Operations

**Name:** Kweyamba Peter  
**Group Role:** Operations and Risk Lead  
**Sprint:** Padding, Strides, Activation Functions and Pooling  
**Assigned Task:** Stride Implementation and Sub-sampling Loop  
**Reviewer:** Frank  
**Team Member Supervised:** Jeremy  

---

## 1. Objective

The primary objective of this task was to implement a shared window geometry mechanism for the Convolutional Neural Network (CNN) project.

Convolution, max pooling and average pooling operations involve sliding a window across an input image or feature map. These operations depend on parameters such as kernel size, padding and stride to determine the positions at which the window is applied.

Implementing window-position calculations separately in each operation could introduce inconsistencies, particularly between forward propagation and backward propagation. Even a small indexing error could result in incorrect gradient calculations and affect the network's training process.

To address this challenge, I implemented a shared window geometry module responsible for:

- Calculating output dimensions.
- Determining sliding window positions.
- Validating window configurations.
- Traversing input regions.
- Mapping padded coordinates to original input coordinates.
- Performing sub-sampling operations.

The main mathematical relationship used is:

$$
O = \left\lfloor \frac{I-K+2P}{S} \right\rfloor + 1
$$

Where:

- $O$ = Output dimension.
- $I$ = Input dimension.
- $K$ = Kernel or window size.
- $P$ = Padding applied to each side.
- $S$ = Stride.

The equation is applied independently to the height and width dimensions.

## 2. Mathematical Foundation

### 2.1 Output Dimension Calculation

The output dimension determines how many positions a sliding window can occupy while moving across an input.

For the height dimension:

$$
H_{out} = \left\lfloor \frac{H_{in}-K_h+2P_h}{S_h} \right\rfloor + 1
$$

For the width dimension:

$$
W_{out} = \left\lfloor \frac{W_{in}-K_w+2P_w}{S_w} \right\rfloor + 1
$$

Where:

- $H_{in}$ and $W_{in}$ represent the input height and width.
- $K_h$ and $K_w$ represent the kernel height and width.
- $P_h$ and $P_w$ represent the padding along each dimension.
- $S_h$ and $S_w$ represent the vertical and horizontal strides.

The use of separate height and width parameters allows the implementation to support rectangular kernels, different padding values and non-uniform strides.

### 2.2 Understanding Stride

Stride determines the number of positions a window moves at each step.

For example:

- **Stride 1:** Moves the window one position at a time.
- **Stride 2:** Moves the window two positions at a time.
- **Non-uniform stride:** Allows different movement along the vertical and horizontal dimensions.

The implementation represents these values using the `Stride` structure.

### 2.3 Understanding Sub-sampling

Sub-sampling reduces the spatial dimensions of an input by retaining selected pixels at specified intervals.

For a sub-sampling factor $S$, with no padding and zero starting offset, the output dimensions are:

$$
H_{out} = \left\lfloor \frac{H_{in}-1}{S_h} \right\rfloor + 1
$$

$$
W_{out} = \left\lfloor \frac{W_{in}-1}{S_w} \right\rfloor + 1
$$

Optional offsets determine the starting position from which pixels are selected.

This operation reduces the amount of spatial information processed by subsequent stages of the network.

## 3. Class and Module Design

The implementation consists of two main structures, several supporting free functions and internal validation helpers.

### 3.1 Overview of Data Structures

| Type | Kind | Data Members | Member Functions |
|---|---|---|---|
| `Stride` | Struct | `h`, `w` | Default constructor, single-value constructor and two-value constructor |
| `WindowGrid` | Struct | Input dimensions, kernel dimensions, padding, stride and output dimensions | `paddedRow()`, `paddedCol()`, `inputRow()`, `inputCol()` |
| `Tensor` | Class (Agatha's implementation) | `data`, `shape` | Constructor and `operator()` |

The `Tensor` class was used as an existing project component rather than reimplemented or owned by this module.

### 3.2 Stride Structure

**Structure created:** `struct Stride`

#### Purpose

The `Stride` structure was introduced to represent the movement of a sliding window along the height and width dimensions.

Since the horizontal and vertical strides may differ, keeping both values in one structure makes the implementation more organized and readable.

For example:

```cpp
Stride(2);
Stride(2, 4);
```

The first declaration represents a stride of 2 in both dimensions, while the second represents a vertical stride of 2 and a horizontal stride of 4.

#### Data Members

| Member | Description |
|---|---|
| `h` | Vertical or row stride. |
| `w` | Horizontal or column stride. |

Both members use `size_t` and default to a value of 1.

#### Constructors

The structure provides three constructors:

1. **Default constructor:** Initializes both dimensions to 1.
2. **Single-value constructor:** Assigns the same stride to both dimensions.
3. **Two-value constructor:** Allows independent vertical and horizontal stride values.

The single-value constructor is declared `explicit` to prevent unintended implicit conversion from an integer to a `Stride` object.

#### Access Control and Usage

The data members are public because the structure contains two simple values without complex internal state.

However, a stride value of zero is invalid. The implementation therefore checks for zero stride values in operations such as:

- `outputSize()`
- `makeWindowGrid()`
- `subsample()`

Invalid values result in a `std::invalid_argument` exception.

The structure is passed to functions that require stride information, particularly `makeWindowGrid()` and `subsample()`.

### 3.3 WindowGrid Structure

**Structure created:** `struct WindowGrid`

#### Purpose

The `WindowGrid` structure provides a common description of the positions occupied by sliding windows over an input image plane.

Its main purpose is to ensure that convolution, pooling and their corresponding backward operations use consistent window positions.

Instead of independently calculating window coordinates in different modules, each operation can use the same validated window geometry.

#### Data Members

| Member | Description |
|---|---|
| `in_h` | Input height. |
| `in_w` | Input width. |
| `kernel_h` | Kernel or window height. |
| `kernel_w` | Kernel or window width. |
| `pad_h` | Padding along the height dimension. |
| `pad_w` | Padding along the width dimension. |
| `stride` | Vertical and horizontal stride values. |
| `out_h` | Calculated output height. |
| `out_w` | Calculated output width. |

#### Member Functions

The structure provides four coordinate-related functions, all declared `const`.

| Function | Purpose |
|---|---|
| `paddedRow(oh)` | Calculates the top-left row coordinate of a window in padded coordinates. |
| `paddedCol(ow)` | Calculates the top-left column coordinate of a window in padded coordinates. |
| `inputRow(oh)` | Converts the window's row position into input coordinates. |
| `inputCol(ow)` | Converts the window's column position into input coordinates. |

The input coordinate functions may return negative positions when a window begins within the padding region.

This allows the implementation to identify padding positions without physically creating a padded copy of the input image.

#### Access Control and Usage

All members are public.

The structure is intended to be created and validated through `makeWindowGrid()`, after which it is normally passed as a `const WindowGrid&` to the processing loops.

This approach provides straightforward access to the window geometry and avoids unnecessary copying.

However, public members introduce a potential risk because external code can modify the values after construction. Therefore, callers are expected to treat the grid as read-only after creation.

A possible future improvement would be to make the data members private and provide read-only accessor functions.

## 4. Free Functions and Their Purposes

In addition to the two main structures, the module provides several free functions within `namespace cnn`.

These functions perform validation, output dimension calculations, coordinate mapping, window traversal and sub-sampling.

### 4.1 Main Functions

| Function | Purpose |
|---|---|
| `isValidWindow(in, K, P, S, &reason)` | Checks whether a window configuration is valid without throwing an exception. It can provide a reason when validation fails. |
| `outputSize(in, K, P, S)` | Calculates the output dimension using the standard window geometry equation. |
| `makeWindowGrid(...)` | Creates and validates a `WindowGrid` using either shared or separate height and width padding values. |
| `forEachWindow(grid, f)` | Iterates through every window position in row-major order. |
| `paddedToInput(...)` | Converts padded coordinates into input coordinates and identifies positions that belong to padding. |
| `windowedOutputShape(shape, Kh, Kw, P, Stride)` | Calculates the output tensor shape in the format `{N, C, H_out, W_out}`. |
| `subsampleSize()` | Calculates the expected output dimensions of a sub-sampling operation. |
| `subsample()` | Performs sub-sampling, retaining pixels at specified intervals and supporting optional offsets. |

### 4.2 Internal Helper Functions

The implementation also contains internal helper functions within:

```cpp
namespace stride_detail
```

These include:

| Function | Purpose |
|---|---|
| `fail` | Handles internal validation failures. |
| `checkWindow` | Checks window configuration requirements. |
| `requireValid` | Ensures that required parameters satisfy the validation rules. |

Keeping these helpers within a separate namespace helps organize internal implementation details and avoids unnecessarily exposing them as part of the main interface.

### 4.3 Window Traversal Using `forEachWindow()`

The `forEachWindow()` function provides a shared mechanism for visiting every valid window position.

It is implemented as a template, allowing different callable objects, including lambda expressions, to be passed as arguments.

The traversal follows row-major order, meaning that positions are visited from left to right across a row before proceeding to the next row.

This approach reduces duplicated indexing logic across the different CNN operations.

### 4.4 Padding Coordinate Mapping

The `paddedToInput()` function maps a coordinate in the padded image back to its corresponding position in the original input.

When the coordinate falls outside the original input, the function identifies it as a padding position.

Padding is treated as an implicit zero, meaning the implementation does not need to allocate another image containing the padded values.

This helps reduce unnecessary memory usage.

## 5. Integration with the CNN Architecture

The module is designed to provide shared window geometry and sub-sampling functionality to other components of the CNN project.

### 5.1 Integration with Tensor

The implementation uses Agatha's existing `Tensor` class.

The `subsample()` function accesses the tensor through its public `data` and `shape` members and constructs the resulting tensor using:

```cpp
Tensor(n, c, oh, ow);
```

This ensures that the sub-sampling operation remains compatible with the project's existing tensor representation.

### 5.2 Integration with Other CNN Components

The planned integration with the other modules is as follows:

1. **Convolution:** Uses `WindowGrid` to determine the positions at which convolution kernels are applied.

2. **Average Pooling:** Uses the shared window geometry to determine the regions over which average values are calculated.

3. **Max Pooling:** Uses the same window positions to identify maximum values and store their corresponding positions for backward propagation.

4. **FeatureBlock:** Uses `windowedOutputShape()` and `isValidWindow()` to validate kernel size, stride and padding configurations before execution.

5. **Padding Module:** Uses `outputSize()` to ensure that output dimension calculations are consistent across the project.

6. **Backward Propagation:** Can reuse the same window geometry to maintain consistency when calculating gradients and distributing them to the appropriate input positions.

### 5.3 Architectural Flow

```text
             Input Tensor
                  |
                  v
          Window Geometry
               (Stride)
                  |
          +-------+-------+
          |               |
          v               v
      Convolution       Pooling
          |          +----+----+
          |          |         |
          |          v         v
          |       Max Pool  Average Pool
          |          |         |
          +----------+---------+
                     |
                     v
               Feature Maps
                     |
                     v
              Further CNN Layers
```

The shared window geometry ensures that the operations use consistent window positions and output dimensions.

## 6. Deliverables

The following files were developed as part of the Week 2 contribution:

| File | Description |
|---|---|
| `include/stride.hpp` | Header-only implementation containing the stride and window geometry structures, validation functions, traversal operations and sub-sampling functionality. |
| `tests/test_stride.cpp` | Unit tests for checking the correctness of the stride and window geometry operations. |
| `examples/stride_demo.cpp` | Demonstration program showing output size calculations, window traversal, strided convolution and sub-sampling. |
| `scripts/check_build.sh` | Build and testing script configured for strict compilation, sanitizers and Valgrind auditing. |

## 7. Limitations and Future Improvements

Although the shared window geometry module provides a common foundation for convolution and pooling operations, some areas can be improved.

1. **Public WindowGrid Members:** The public data members allow external code to modify the grid after construction. Future improvements could introduce private members and read-only accessors to protect the grid's consistency.

2. **Dependence on Caller Discipline:** Since the grid is expected to remain unchanged after creation, its reliability partly depends on other modules treating it as read-only.

3. **Integration with Other Modules:** The full benefits of the shared geometry mechanism depend on convolution, pooling and backward propagation consistently using the same implementation.

4. **Further Performance Optimization:** The current implementation focuses on correctness and code reuse. Additional performance improvements can be considered as the CNN architecture grows.

Future work will focus on ensuring that all relevant CNN operations use the shared window geometry and that forward and backward propagation maintain consistent indexing.

## 8. Conclusion

The Week 2 task established a shared window geometry mechanism for the CNN project through the implementation of the `Stride` and `WindowGrid` structures.

The module provides consistent output dimension calculations, window coordinate mapping, parameter validation, window traversal and sub-sampling operations.

By centralizing these operations, the implementation reduces duplicated indexing logic and helps prevent inconsistencies between convolution, pooling and their corresponding backward propagation stages.

The use of the existing `Tensor` class also ensures compatibility with the wider CNN architecture.

Overall, this contribution provides an important foundation for the reliable implementation of convolutional and pooling operations while supporting the project's broader objective of developing a Convolutional Neural Network from scratch using C++.

## References

[1] I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*. Cambridge, MA, USA: MIT Press, 2016.

[2] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.