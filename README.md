# Summer-recap

## How to run me?
1. Install the package with ```pip install -e .```
2. Open new terminal and run:

 ```docker run -d -p 6379:6379 --name recap-redis redis:alpine```. 
 
 If container already exists just run
```docker start -a recap-redis```

3. Open another terminal and run arq with 

```arq src.worker.settings.WorkerSettings```. 

This is a Python module so make sure you activated the environment you installed the package to.

4. Open yet another terminal and finally launch the app with ```python -m fastapi dev src/api/main.py```
