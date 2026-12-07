Create a professional mathematical animation video using Manim Community Edition on the topic “Derivation of Marshallian Demand Function” for undergraduate Economics students.

Video specifications:

* Duration: 3–5 minutes
* Resolution: 1920 × 1080 (Full HD)
* Background: Dark black
* Style: 3Blue1Brown-inspired mathematical animation
* Language: English
* Use LaTeX equations, smooth transitions and colour-coded variables.
* Avoid overlapping equations and text.

Scene 1: Introduction
Display the title “Marshallian Demand Function”.

Explain that Marshallian demand represents the quantity of a commodity demanded by a consumer who maximizes utility subject to a given income and market prices.

Scene 2: Consumer’s optimization problem

Display the utility function:

U(x,y) = xy

Display the budget constraint:

pₓx + pᵧy = I

Explain the meaning of each variable using different colours.

Scene 3: Lagrangian function

Animate the formation of the Lagrangian function:

L = xy + λ(I − pₓx − pᵧy)

Scene 4: First-order conditions

Show the differentiation process step by step:

∂L/∂x = y − λpₓ = 0

∂L/∂y = x − λpᵧ = 0

∂L/∂λ = I − pₓx − pᵧy = 0

Rearrange the first two equations:

y = λpₓ

x = λpᵧ

Divide the equations and obtain:

y/x = pₓ/pᵧ

Therefore:

y = pₓx/pᵧ

Scene 5: Derivation of Marshallian demand

Substitute the value of y into the budget constraint.

pₓx + pᵧ(pₓx/pᵧ) = I

Animate the cancellation of pᵧ.

pₓx + pₓx = I

2pₓx = I

Finally, highlight the Marshallian demand functions inside glowing rectangular boxes:

x* = I/(2pₓ)

y* = I/(2pᵧ)

Scene 6: Numerical example

Assume:

I = ₹100

pₓ = ₹5

pᵧ = ₹5

Calculate:

x* = 100/(2 × 5) = 10

y* = 100/(2 × 5) = 10

Maximum utility = 10 × 10 = 100

Scene 7: Graphical representation

Draw the X-axis and Y-axis.

Animate the budget line:

5x + 5y = 100

Draw three indifference curves representing utility levels 50, 100 and 150.

Highlight the equilibrium point E(10,10), where the budget line is tangent to the highest attainable indifference curve.

Draw dotted lines from the equilibrium point to both axes.

Scene 8: Derivation of the Marshallian demand curve

Gradually reduce the price of commodity X while keeping income and the price of Y constant.

Show the rotation of the budget line and movement of consumer equilibrium.

Use the following values:

* pₓ = ₹10, x = 5
* pₓ = ₹5, x = 10
* pₓ = ₹2.5, x = 20

Simultaneously plot these points on a separate price–quantity graph to construct the downward-sloping Marshallian demand curve.

Scene 9: Indirect utility function

Substitute the Marshallian demand functions into the original utility function.

V = [I/(2pₓ)] × [I/(2pᵧ)]

Highlight the final result:

V = I²/(4pₓpᵧ)

Scene 10: Conclusion

Summarize the following properties:

* Utility maximization
* Fixed money income
* Homogeneity of degree zero in prices and income
* Incorporates both income and substitution effects
* Also known as ordinary or uncompensated demand

End with the title “Thank You”.

Generate complete, executable Python code using Manim Community Edition. Use MathTex, TransformMatchingTex, Write, Create, ValueTracker and always_redraw wherever appropriate. Ensure all equations are mathematically correct and animations are synchronized with suitable pauses for voice-over narration.
