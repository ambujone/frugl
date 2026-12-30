# Free notebooks

**Your AI reads 138 of 187 new receipts fully right after 6 minutes on a free graphics card.** Open a
notebook, click **Runtime > Run all** and keep the tab open. You need a Google account and nothing
to install:

| Your AI learns to | Start | Time | Before | After |
|---|---|---|---|---|
| Read receipts: each item with its count and price and the total | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/receipt.ipynb) | 6 minutes | 2 of 187 right | **138 of 187 right** |
| Write the next step in a support chat with every detail | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/support.ipynb) | 7 minutes | 43 of 400 right | **284 of 400 right** |
| Sort mail, tickets and requests, no graphics card needed | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/examples/quickstart/frugl-quickstart.ipynb) | 8 minutes | 0 of 300 right | **275 of 300 right** |
| Turn a request to a home assistant into an action with every detail | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/assistant.ipynb) | 21 minutes | 17 of 400 right | **239 of 400 right** |
| Write shorter quantum circuits, no graphics card needed | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/circuits.ipynb) | 20 minutes | 56.5 gates with PyZX | **48.5 gates** |
| Resist 12 known tricks, no graphics card needed | [Start on Colab](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/trick.ipynb) | 30 minutes | fooled in 231 of 240 tries | **fooled in 3 of 240** |

**Bring your own table.** The first four have a cell for it. The [jobs
page](https://ambujone.github.io/frugl/jobs.html) has every answer for receipts and the home assistant.

<sub>Right means that every detail is right on test questions that are never in the training. Before is the
same model without the training and for circuits it is the Steiner-Gauss method of PyZX. The receipts and the
support chats ran on a free T4 at Kaggle with frugl 0.5.16. The home assistant ran on free Colab with frugl
0.5.7. The three that need no graphics card ran on 2 processor cores of a free computer at Kaggle with frugl
0.5.16.</sub>
