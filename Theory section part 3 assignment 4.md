## Question 6 – Basic Gradient Calculations

---

### (a) What is the expected gradient of \( y = x^2 + 3x \) with respect to \( x \)?
The function is:
\[
y = x^2 + 3x
\]

The derivative of \( y \) with respect to \( x \) is:
\[
\frac{dy}{dx} = 2x + 3
\]

For \( x = 2.0 \):
\[
\frac{dy}{dx} = 2(2.0) + 3 = 7.0
\]

Therefore, when we run the PyTorch code:

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
y = x**2 + 3 * x
y.backward()
print("x.grad =", x.grad)

then output will be 
x.grad = tensor([7.])


---

(b) What happens if you set requires_grad=False on x?
When you create a tensor with requires_grad=False, PyTorch does not track operations performed on it.
No computational graph is built, and thus no gradient information is stored.
If we run:

x = torch.tensor([2.0], requires_grad=False)
y = x**2 + 3 * x
y.backward()

you get an error: 

RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn

That’s because PyTorch has no record of how y depends on x — it treats x as a constant, not as a variable to differentiate.
In summary:
When requires_grad=False, no gradients are computed or stored.

---
(c) If we create torch.tensor() without specifying requires_grad, will the gradients be tracked?
No — by default, PyTorch creates tensors with requires_grad=False.
You must explicitly set requires_grad=True to track gradients.
Example:

a = torch.tensor([5.0])        # requires_grad=False by default
print(a.requires_grad)         # Output: False

Result:
Gradients are not tracked unless explicitly enabled.

Final Answer Summary
a) Expected gradient: 2x+3=7 for x=2.
b) If requires_grad=False: no gradient tracking → error on .backward().
c) By default, requires_grad=False; must explicitly enable it to compute gradients.

---------

## Question 7 – Introduce Weights

---

### (a) When we train neural networks we are interested in gradients with respect to the weights `w`. Add `print("w.grad =", w.grad)` to the code. What is the result and why?

Let’s start with the given code:

```python
import torch

x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0])
y = w[0] * x**2 + w[1] * x
y.backward()
print("x.grad =", x.grad)
print("w.grad =", w.grad)

output:

x.grad = tensor([7.])
w.grad = None

Explanation:
- w.grad is None because PyTorch did not track gradients for w.
By default, torch.tensor() creates tensors with requires_grad=False,
so no gradient information is stored for w during backpropagation.
- To compute gradients with respect to w, we must create w with
requires_grad=True


---
(b) Modify the code to calculate and print the gradient with respect to w.
Here’s the corrected version:

import torch

# Create tensors with gradient tracking
x = torch.tensor([2.0], requires_grad=True)
w = torch.tensor([1.0, 3.0], requires_grad=True)

# Define the function y = w[0]*x^2 + w[1]*x
y = w[0] * x**2 + w[1] * x

# Backpropagate
y.backward()

# Print gradients
print("x.grad =", x.grad)
print("w.grad =", w.grad)

expected output:
x.grad = tensor([7.])
w.grad = tensor([4., 2.])


----
(c) If we create torch.tensor() without specifying requires_grad, will the gradients be tracked?
No. By default:

torch.tensor([1.0, 3.0])

creates a tensor without gradient tracking (requires_grad=False).
Gradients will only be calculated if requires_grad=True is explicitly set.

You can confirm this:
w = torch.tensor([1.0, 3.0])
print(w.requires_grad)   # Output: False

If you later decide to enable it:
w.requires_grad_(True)

Result:
Gradients are not tracked unless explicitly requested.

-------
## Question 8 – Breaking the Graph

---

### Given code
```python
import torch

x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.detach()
w = z * 2
w.backward()   # This will raise an error

fail?
The error occurs because .detach() creates a new tensor that shares the same data as y but is disconnected from the computational graph.
This means:
z does not require gradients.
When we compute w = z * 2, that operation is also detached from x.
Therefore, w.backward() cannot propagate gradients back to x.
Error message:

RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn

Fix – Allow gradients to flow back to x while still using z

We can use z = y.detach().requires_grad_(True)
or clone the tensor to re-enable gradient tracking:
import torch

x = torch.tensor([1.0], requires_grad=True)
y = x * 3
z = y.detach().clone().requires_grad_(True)
w = z * 2
w.backward()

print("z.grad =", z.grad)
print("x.grad =", x.grad)

Result:
z.grad is computed with respect to z.
x.grad will remain None because we explicitly detached it.
This pattern is useful when you need to stop gradients temporarily (e.g., during adversarial training or feature extraction) but continue gradient flow afterward.


-------

Question 9 – Gradient Accumulation

import torch

x = torch.tensor([1.0], requires_grad=True)

y1 = x * 2
y1.backward()
print("After first backward: x.grad =", x.grad)

y2 = x * 3
y2.backward()
print("After second backward: x.grad =", x.grad)

What happens with x.grad?
Output:
After first backward: x.grad = tensor([2.])
After second backward: x.grad = tensor([5.])

Explanation:
PyTorch accumulates gradients by default.
That means after each call to .backward(), the new gradient is added to the existing one in x.grad.
Mathematically:
x.grad=2+3=5

This behavior is intentional — it allows accumulation across multiple mini-batches in training.

How to avoid accumulation
If you want to recompute gradients fresh each time, you must zero them out before the next backward pass:

import torch

x = torch.tensor([1.0], requires_grad=True)

y1 = x * 2
y1.backward()
print("After first backward: x.grad =", x.grad)

x.grad.zero_()  # Reset gradients before next backward

y2 = x * 3
y2.backward()
print("After second backward: x.grad =", x.grad)

output:

After first backward: x.grad = tensor([2.])
After second backward: x.grad = tensor([3.])

------