import keras
from datetime import datetime

def train_model(model, X_train, y_train, model_name, epochs=50, early_stopping=True, patience=50, verbose = 1):
    """Fit a compiled Keras model and record its training run in TensorBoard.

    Pass matching feature and target arrays as `X_train` and `y_train`.
    Keras reserves the last 20% of the supplied arrays for validation
    and fits the remaining examples in batches of 32. `epochs` is the
    maximum number of passes and `verbose` controls the fit output.

    With `early_stopping=True`, training stops after `patience` epochs
    without an improvement in validation loss and restores the weights
    from the best validation epoch.

    Returns the fitted model and its Keras `History`. TensorBoard writes
    metrics and weight histograms to `logs/<model_name>` relative to the
    current working directory. Use a distinct model name for each run
    you want to compare, then call `start_tensorboard()` for launch
    instructions.
    """
    
    log_dir = f"logs/{model_name}"
    tensorboard_callback = keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    
    callbacks = [tensorboard_callback]
    
    if early_stopping:
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        callbacks.append(early_stop)
    
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=32,
        callbacks=callbacks,
        verbose=verbose
    )
    
    return model, history



def eval_model(model, X_test, y_test, model_name=None):
    """Evaluate a compiled MSE/MAE regression model on held-out examples.

    Pass test features preprocessed the same way as the training features
    and targets on the scale the model predicts. `model_name` labels the
    printed summary. Returns a tuple containing test MSE, test MAE, and R².
    """
    from sklearn.metrics import r2_score
    
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    y_pred = model.predict(X_test, verbose=0)
    r2 = r2_score(y_test, y_pred)
    
    if model_name:
        print(f"\n{'='*50}")
        print(f"  {model_name} - Test Results")
        print(f"{'='*50}")
    else:
        print(f"\n{'='*50}")
        print(f"  Test Results")
        print(f"{'='*50}")
    
    print(f"  Test Loss (MSE): {test_loss:,.2f}")
    print(f"  Test MAE:        {test_mae:.2f}")
    print(f"  R² Score:        {r2:.4f} ({r2*100:.2f}% variance explained)")
    print(f"{'='*50}\n")
    
    return test_loss, test_mae, r2



def start_tensorboard(logs_dir='logs', port=6006):
    """Print launch instructions for TensorBoard locally and on course Azure ML.

    Run a training cell first to create TensorBoard event files.
    `logs_dir` is the parent of the model run directories and is
    resolved from the current working directory. `port` sets the port
    passed to the terminal command and shown in the browser URL.

    From the repository root, run
    `uv run tensorboard --logdir exercise_8/logs --port 6006`
    and open `http://localhost:6006`. On the course's Sweden Central
    Azure ML compute instance, run the Azure command printed by this
    helper from a terminal on that same compute instance.

    Returns the course Azure proxy URL if the log directory exists.
    Otherwise, prints how to generate logs and returns `None`.
    """
    import os
    import socket

    logs_path = os.path.abspath(logs_dir)
    local_url = f"http://localhost:{port}"
    print("TensorBoard setup")
    has_logs = os.path.isdir(logs_path)
    if not has_logs:
        print(f"No logs found at {logs_path}. Run a training cell first.")

    print("\nLocal setup")
    print(f'1. In a terminal, run: uv run tensorboard --logdir "{logs_path}" --port {port}')
    print(f"2. Open {local_url} in your browser. Keep the terminal running.")

    if not has_logs:
        return None

    hostname = socket.gethostname()
    azure_url = f"https://{hostname}-{port}.swedencentral.instances.azureml.ms"
    print("\nCourse Azure ML setup (Sweden Central)")
    print("1. Open a terminal on the compute instance that runs the notebook.")
    print(f'2. Run: tensorboard --logdir "{logs_path}" --host 0.0.0.0 --port {port}')
    print(f"3. Open {azure_url} in your browser.")
    return azure_url
