import multiprocessing
import random
import time

# Worker function
def worker(queue):
    while True:
        time.sleep(0.1)  # Simulate some work
        result = random.choice([True, False])  # Simulate a True or False result
        queue.put(result)  # Put the result in the queue

if __name__ == "__main__":
    num_cores = 12  # Number of processes (or CPU cores) to use
    target_true_count = 50  # Number of True outcomes required
    true_count = 0  # Counter for True results
    
    # Create a shared Queue for communication
    queue = multiprocessing.Queue()

    # List to store references to worker processes
    processes = []

    # Start worker processes
    for _ in range(num_cores):
        p = multiprocessing.Process(target=worker, args=(queue,))
        p.start()
        processes.append(p)

    # Main loop to collect results
    results = []
    while true_count < target_true_count:
        result = queue.get()  # Get the result from the queue
        results.append(result)
        
        if result is True:
            true_count += 1

        print(f"True count so far: {true_count}")

    # Once the target number of True outcomes is reached, terminate the workers
    for p in processes:
        p.terminate()
        p.join()

    print(f"Final True count: {true_count}")
