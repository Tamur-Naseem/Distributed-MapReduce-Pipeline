"""
=============================================================================
Project: Distributed MapReduce Pipeline for Large-Scale Text Embedding and
         K-Means Clustering with Dynamic Load Balancing
Author:  Taimoor Naseem
Roll No: 2K23-BSCS-415(Y)
Institution: NFC Institute of Engineering & Technology, Multan
Course:  Programming And Distributed Computing Lab (6th Semester)
Submitted to: Mam Amna
=============================================================================
"""

import numpy as np
import time
import threading
from concurrent.futures import ThreadPoolExecutor
import matplotlib

# CRITICAL FIX: Forces Matplotlib to render in background memory, preventing Windows UI deadlocks.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import streamlit as st


# ==========================================
# 1. ORCHESTRATOR & DYNAMIC WORKERS
# ==========================================
def parallel_kmeans_dynamic(data, k, max_iterations=10, num_workers=4, micro_chunks=60):
    """
    Uses ThreadPoolExecutor for automatic dynamic load balancing.
    Workers pull chunks as soon as they are free.
    """
    num_samples, num_features = data.shape
    np.random.seed(42)
    centroids = data[np.random.choice(num_samples, k, replace=False)]

    # Thread-safe dictionary to track CPU time for the metrics graph
    thread_stats = {}
    stats_lock = threading.Lock()

    def map_chunk(chunk_start, chunk_end, current_centroids):
        """The Map Phase: Vectorized distance calculation."""
        calc_start = time.time()
        data_chunk = data[chunk_start:chunk_end]
        distances = np.linalg.norm(data_chunk[:, np.newaxis] - current_centroids, axis=2)
        labels = np.argmin(distances, axis=1)
        calc_time = time.time() - calc_start

        # Track which thread did the work for our metrics
        t_id = threading.get_ident()
        with stats_lock:
            if t_id not in thread_stats:
                thread_stats[t_id] = 0.0
            thread_stats[t_id] += calc_time

        return chunk_start, chunk_end, labels

    pipeline_start = time.time()
    all_labels = np.zeros(num_samples, dtype=int)

    # Slice data into index instructions
    chunk_size = int(np.ceil(num_samples / micro_chunks))
    indices = [(i * chunk_size, min((i + 1) * chunk_size, num_samples))
               for i in range(micro_chunks) if i * chunk_size < num_samples]

    # Automatic Worker Pool
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for iteration in range(max_iterations):

            # Send all micro-chunks to the pool
            futures = [executor.submit(map_chunk, s, e, centroids) for s, e in indices]

            # Reduce Phase: Stitch results as they complete
            for future in futures:
                s, e, labels = future.result()  # Will also instantly catch any hidden errors
                all_labels[s:e] = labels

            # Calculate new centroids
            new_centroids = np.zeros((k, num_features))
            for i in range(k):
                cluster_points = data[all_labels == i]
                if len(cluster_points) > 0:
                    new_centroids[i] = np.mean(cluster_points, axis=0)
                else:
                    new_centroids[i] = centroids[i]

            if np.allclose(centroids, new_centroids):
                break
            centroids = new_centroids

    pipeline_time = time.time() - pipeline_start

    # Format stats back into worker_id format for the graph
    worker_stats = {i: {'compute': 0, 'idle': 0} for i in range(num_workers)}
    for i, (t_id, c_time) in enumerate(list(thread_stats.items())[:num_workers]):
        worker_stats[i]['compute'] = c_time
        worker_stats[i]['idle'] = pipeline_time - c_time

    return centroids, all_labels, worker_stats


# ==========================================
# 2. SEQUENTIAL BASELINE
# ==========================================
def sequential_kmeans(data, k, max_iterations=10):
    num_samples, num_features = data.shape
    np.random.seed(42)
    centroids = data[np.random.choice(num_samples, k, replace=False)]

    for iteration in range(max_iterations):
        distances = np.linalg.norm(data[:, np.newaxis] - centroids, axis=2)
        labels = np.argmin(distances, axis=1)

        new_centroids = np.zeros((k, num_features))
        for i in range(k):
            cluster_points = data[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)
            else:
                new_centroids[i] = centroids[i]

        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    return centroids, labels


# ==========================================
# 3. VISUALIZATION GENERATOR
# ==========================================
def generate_dynamic_graphs(seq_time, par_time, speedup, efficiency, cores, worker_stats):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Dynamic MapReduce Pipeline Performance Metrics', fontsize=16, fontweight='bold')

    ax1.bar(['Sequential\n(1 Core)', f'Parallel\n({cores} Threads)'], [seq_time, par_time],
            color=['#e63946', '#457b9d'])
    ax1.set_title('Execution Time Comparison')
    ax1.set_ylabel('Seconds')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)

    for i, v in enumerate([seq_time, par_time]):
        ax1.text(i, v + (max([seq_time, par_time]) * 0.02), f'{v:.2f}s', ha='center', va='bottom', fontweight='bold')

    ax2.bar(['Speedup (x)', 'Efficiency (%)'], [speedup, efficiency], color=['#2a9d8f', '#e9c46a'])
    ax2.set_title('Parallelization Metrics')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)

    ax2.text(0, speedup + (max([speedup, efficiency]) * 0.02), f'{speedup:.2f}x', ha='center', va='bottom',
             fontweight='bold')
    ax2.text(1, efficiency + (max([speedup, efficiency]) * 0.02), f'{efficiency:.1f}%', ha='center', va='bottom',
             fontweight='bold')

    workers = [f'W-{i}' for i in range(cores)]
    compute_times = [worker_stats[i]['compute'] for i in range(cores)]
    idle_times = [worker_stats[i]['idle'] for i in range(cores)]

    ax3.bar(workers, compute_times, label='Active Compute', color='#2a9d8f')
    ax3.bar(workers, idle_times, bottom=compute_times, label='Pipeline Overhead', color='#e76f51')
    ax3.set_title('Worker CPU Utilization')
    ax3.set_ylabel('Total Time (Seconds)')
    ax3.legend()
    ax3.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    return fig


# ==========================================
# 4. STREAMLIT GUI
# ==========================================
if __name__ == '__main__':
    st.set_page_config(layout="wide", page_title="MapReduce K-Means")

    st.title("Distributed MapReduce K-Means Pipeline")
    st.write("Adjust the dataset and hardware parameters below, then run the clustering pipeline.")

    col1, col2, col3 = st.columns(3)
    with col1:
        num_docs = st.slider("Number of Documents", min_value=10000, max_value=500000, value=250000, step=10000)
    with col2:
        worker_count = st.slider("Number of Workers (Threads)", min_value=1, max_value=8, value=4)
    with col3:
        k_clusters = st.slider("Number of Clusters (K)", min_value=2, max_value=10, value=5)

    if st.button("Run Clustering Pipeline", type="primary"):
        # Added visual tracking so you can see where it is
        status_text = st.empty()
        status_text.info("Generating dataset...")

        dimensions = 150
        micro_chunks = 60
        data = np.random.rand(num_docs, dimensions).astype(np.float32)

        status_text.info(f"Dataset generated ({data.nbytes / (1024 ** 2):.2f} MB). Running Sequential Baseline...")
        start_time = time.time()
        _, _ = sequential_kmeans(data, k=k_clusters, max_iterations=10)
        seq_time = time.time() - start_time

        status_text.info("Sequential complete. Running Dynamic Parallel Pipeline...")
        start_time = time.time()
        _, _, worker_stats = parallel_kmeans_dynamic(
            data, k=k_clusters, max_iterations=10,
            num_workers=worker_count, micro_chunks=micro_chunks
        )
        par_time = time.time() - start_time

        speedup = seq_time / par_time
        efficiency = (speedup / worker_count) * 100

        status_text.success("Processing Complete! Rendering graphs...")

        met1, met2, met3, met4 = st.columns(4)
        met1.metric("Sequential Time", f"{seq_time:.2f}s")
        met2.metric("Parallel Time", f"{par_time:.2f}s")
        met3.metric("Total Speedup", f"{speedup:.2f}x")
        met4.metric("Hardware Efficiency", f"{efficiency:.1f}%")

        st.markdown("---")
        fig = generate_dynamic_graphs(seq_time, par_time, speedup, efficiency, worker_count, worker_stats)
        st.pyplot(fig)