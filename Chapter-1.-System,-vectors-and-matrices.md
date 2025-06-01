# Chapter 1. System, vectors and matrices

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

$$\begin{array}{rr}
\text{Coefficient matrix} & \text{Augmented matrix} \\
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
    \end{array}\right) 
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

Here is the translation to English:

---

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

Here is the translation to English:

---

> Rouché–Frobenius Theorem
>
> Given a system of $m$ equations and $n$ unknowns, we have:
> 1. If $n = p = \bar{p} \quad \Leftrightarrow \quad$ The system is consistent and determined.
> 2. If $n > p = \bar{p} \quad \Leftrightarrow \quad$ The system is consistent and undetermined.
> 3. If $p \neq \bar{p} \quad \Leftrightarrow \quad$ The system is inconsistent.
>
The set of elementary operations we perform on the matrix may vary, but the row echelon matrix will always be the same (unique). This leads to multiple ways of reducing a system and, therefore, to multiple algorithms that reduce the matrix using different criteria, even though the same reduction method is followed.

The next example will discuss how to reduce a given matrix with the GJ method. We will go through the steps and explain the criteria chosen for the algorithm.