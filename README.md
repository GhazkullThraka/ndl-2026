# NDL26 Deep Learning | Exercise notes

This repository contains notebooks and supporting files for the NDL3 Deep Learning exercises. Materials are available for lectures that have taken place and for the next lecture.

## Available lectures

| Lecture | Materials | Topic |
| --- | --- | --- |
| 1 | [Exercise 8](exercise_8/) | Keras fundamentals |

## Getting started

1. Use Python 3.11 and run `uv sync` from the repository root to install the dependencies.
2. Open [Keras introduction](exercise_8/keras_intro.ipynb) with the project environment as your Jupyter kernel and `exercise_8` as the working directory.
3. Explore [activation functions](exercise_8/activation_functions.ipynb) and [other layer types](exercise_8/other_layers.ipynb).

The first exercise covers activation functions, dropout, batch normalization, skip connections, and the Keras Functional API.

## TensorBoard

Run the training cells in the Lecture 1 Keras notebook with `exercise_8` as the notebook's working directory. The training helper writes a separate run to `exercise_8/logs/<model_name>`.

From the repository root, run:

```sh
uv run tensorboard --logdir exercise_8/logs --port 6006
```

Keep the terminal running and open [http://localhost:6006](http://localhost:6006). In TensorBoard, **Scalars** shows training and validation loss, and **Histograms** shows model weights. Rerunning a notebook cell that clears logs removes previous TensorBoard runs.

On the course Azure ML compute instance, call `start_tensorboard()` after training for its terminal command and proxy URL.
