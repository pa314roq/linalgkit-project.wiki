## Gauss-Jordan method. Rouchè-Frobenious theorem

Consider a system of $m$ linear equations and $n$ unknowns,

$$
\left\\{
\begin{array}{ccccccccc}
a_{11} x_1 &+& a_{12} x_2 &+& \cdots &+& a_{1n} x_n &=& b_1 \\
a_{21} x_1 &+& a_{22} x_2 &+& \cdots &+& a_{2n} x_n &=& b_2 \\
\vdots     & & \vdots     & &        & & \vdots     & & \vdots \\
a_{m1} x_1 &+& a_{m2} x_2 &+& \cdots &+& a_{mn} x_n &=& b_m \\
\end{array}
\right.
$$

There are two matrices associated with a system like the previous one:

$$\begin{array}{cc}
    \left(\begin{array}{cccc}
    a_{11} & a_{12} & \cdots & a_{1n} \\
    a_{21} & a_{22} & \cdots & a_{2n} \\
    \vdots & \vdots & \ddots & \vdots \\
    a_{m1} & m_{m2} & \cdots & a_{mn}
    \end{array}\right)
    &
    \left(\begin{array}{cccc|c}
    a_{11} & a_{12} & \cdots & a_{1n} & b_1 \\
    a_{21} & a_{22} & \cdots & a_{2n} & b_2 \\
    \vdots & \vdots & \ddots & \vdots & \vdots \\
    a_{m1} & a_{m2} & \cdots & a_{mn} & b_m
    \end{array}\right) \\
\text{Coefficient matrix} & \text{Augmented matrix}
\end{array}$$

- The _coefficient matrix_ contains only the coefficients of the system.
- The _augmented matrix_ contains the coefficients and the independent terms (constants on the other side of the equation).

If the augmented matrix of the previous system is,

$$\left(\begin{array}{cccc|c}
    a_{11} & a_{12} & \cdots & a_{1n} & b_1 \\
    a_{21} & a_{22} & \cdots & a_{2n} & b_2 \\
           &        & \vdots &        & \vdots \\
    a_{m1} & a_{m2} & \cdots & a_{mn} & b_m
\end{array}\right)$$

> The _Gauss-Jordan reduction method_ (GJ) consists of reducing the augmented matrix of the system to its _reduced row echelon form_ using _elementary row operations_ (operations among the system's equations). From this last matrix, we can directly obtain the solution to the system, if it exists.

The reduced row echelon matrix is a matrix with the following characteristics:

The reduced row echelon matrix is a matrix with the following characteristics:

<p align="center">
    <img src="../figures/fig_reduced_matrix.svg" alt="Reduced row echelon matrix" width=20%/>
</p>

1. Each step has height one.
2. All numbers below the steps are zero.
3. In every corner of each step, there is a 1.
4. Every column containing a step has all its elements zero (except for the step itself, which is 1).

>In general, systems can be _consistent_ if they admit at least one solution, or _inconsistent_ if the system has no solution. If they are consistent, they are called _determined_ if they have a unique solution; or _undetermined_ if they have infinitely many solutions.

In the study of solutions to a system of equations with $m$ equations and $n$ unknowns, the steps obtained in the coefficient and augmented matrices (when we reduce them) are crucial. Let $A$ be the coefficient matrix of the system and $\bar{A}$ the augmented matrix. When we reduce the system using GJ, both matrices become row echelon: let $p$ and $\bar{p}$ be the steps of the reduced coefficient and augmented matrices, respectively. Then, to determine the compatibility of the system, it is only necessary to compare the number of unknowns $n$ with the steps $p$ and $\bar{p}$:

> Rouché–Frobenius Theorem
>
> Given a system of $m$ equations and $n$ unknowns, we have:
> 1. If $n = p = \bar{p} \quad \Leftrightarrow \quad$ The system is consistent and determined.
> 2. If $n > p = \bar{p} \quad \Leftrightarrow \quad$ The system is consistent and undetermined.
> 3. If $p \neq \bar{p} \quad \Leftrightarrow \quad$ The system is inconsistent.
>
The set of elementary operations we perform on the matrix may vary, but the row echelon matrix will always be the same (unique). This leads to multiple ways of reducing a system and, therefore, to multiple algorithms that reduce the matrix using different criteria, even though the same reduction method is followed.

The next example will discuss how to reduce a given matrix with the GJ method. We will go through the steps and explain the criteria chosen for the algorithm.

## Working example

Let's start reducing the following matrix:

```python
matrix = np.array([[1, 2, 3, 4, 5],
                   [2, 4, 6, 8, 10],
                   [3, 8, 9, 12, 18],
                   [4, 11, 12, 17, 20]])
```

We have a $4 \times 5$ matrix from which we want to obtain its reduced row echelon form using Gauss–Jordan elimination (GJ). As previously mentioned, there are multiple ways to reduce a matrix, but the row echelon matrix obtained must be the same for everyone. Let's begin by looking at one of the possible ways to implement the GJ method.

First, take a copy of the original matrix on which we will perform elementary row operations:

```python
# Copy of the matrix and shape
A = matrix.astype(float).copy()
m, n = matrix.shape
```
where we have changed the matrix datatype in order to perform operations.

The GJ method begins by taking the first row of the matrix: the first element of that row will be used to eliminate the elements below it. Let’s call `k` the index of the row we are focusing on, and `l` the index of the column where the first element of row `k` is located. These two indices will define each step of our algorithm.

### Step `k = l = 0`

Obviously, at this step, we are taking the first row and column of the matrix, which can be schematically represented as follows:

````plaintext
            l = 0
              |
k = 0 ---> [[ 1  2  3  4  5]
            [ 2  4  6  8 10]
            [ 3  8  9 12 18]
            [ 4 11 12 17 20]]
````

These two indices represent the row `row = A[k, l:]` and the column `col = A[k:, l]` of `A`, which will be useful for the operations we are going to perform:

```python
# Prepare row and column of the matrix
k, l = 0, 0
col = A[k:, l]
row = A[k, l:]
```

> **Note.** It is possible that the first row we take is not very convenient and we may want to pivot with another, more manageable one. In this case, the first row has a 1 in its first element, which is one of the most convenient situations: let’s leave the pivoting problem for a later step.

Now let’s perform the elementary row operations. To do this, we need to use the first row to eliminate the coefficients along column `l`. We can do this as follows:

```python
print("Full matrix:")
print(A)

# Indices of the rows to be eliminated
idx = np.arange(m)
idx = idx[idx != k] # All rows except the one we are focusing on

# Subarray and coefficients
block = A[idx, l:]  # Subarray of the selected rows
coef = block[:, [0]]    # First coefficients of those rows

print("Block to eliminate:")
print(block)
print("First coefficients:")
print(coef)

# Operation
A[idx, l:] = block - coef * row # Elementary row operations

print("After the operation:")
print(A)
```
which yields:
```plaintext
Full matrix:
[[ 1.  2.  3.  4.  5.]
 [ 2.  4.  6.  8. 10.]
 [ 3.  8.  9. 12. 18.]
 [ 4. 11. 12. 17. 20.]]
Block to eliminate:
[[ 2.  4.  6.  8. 10.]
 [ 3.  8.  9. 12. 18.]
 [ 4. 11. 12. 17. 20.]]
Fist coefficients:
[[2.]
 [3.]
 [4.]]
After the operation:
[[1. 2. 3. 4. 5.]
 [0. 0. 0. 0. 0.]
 [0. 2. 0. 0. 3.]
 [0. 3. 0. 1. 0.]]
```
The final print shows that we succeed to eliminate the elements of the first column.

### Step `k = l = 1`


