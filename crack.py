import hashlib
import time
import itertools
import string
import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule

# =============================================================================
#  1. CUDA C KERNEL for GPU-side MD5 Hashing
#
#  This C code is compiled at runtime by PyCUDA. It contains a self-contained
#  MD5 implementation that will run on the GPU. Each GPU thread will execute
#  this code on a different password candidate.
# =============================================================================

cuda_kernel_code = """
#include <stdint.h>

// Note: This is a simplified MD5 implementation for demonstration.
// For production use, a more robust and heavily optimized library would be used.

// MD5 constants
#define F(x, y, z) (((x) & (y)) | ((~x) & (z)))
#define G(x, y, z) (((x) & (z)) | ((y) & (~z)))
#define H(x, y, z) ((x) ^ (y) ^ (z))
#define I(x, y, z) ((y) ^ ((x) | (~z)))

#define ROTATE_LEFT(x, n) (((x) << (n)) | ((x) >> (32-(n))))

// MD5 transformation rounds
#define FF(a, b, c, d, x, s, ac) { \\
 (a) += F ((b), (c), (d)) + (x) + (uint32_t)(ac); \\
 (a) = ROTATE_LEFT ((a), (s)); \\
 (a) += (b); \\
}
#define GG(a, b, c, d, x, s, ac) { \\
 (a) += G ((b), (c), (d)) + (x) + (uint32_t)(ac); \\
 (a) = ROTATE_LEFT ((a), (s)); \\
 (a) += (b); \\
}
#define HH(a, b, c, d, x, s, ac) { \\
 (a) += H ((b), (c), (d)) + (x) + (uint32_t)(ac); \\
 (a) = ROTATE_LEFT ((a), (s)); \\
 (a) += (b); \\
}
#define II(a, b, c, d, x, s, ac) { \\
 (a) += I ((b), (c), (d)) + (x) + (uint32_t)(ac); \\
 (a) = ROTATE_LEFT ((a), (s)); \\
 (a) += (b); \\
}

// Main device function to compute MD5 for a single word
__device__ void compute_md5(const char* word, int len, uint32_t* hash_out) {
    uint32_t state[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    uint8_t buffer[64];
    
    // Simplified padding for this specific use case
    for(int i = 0; i < len; ++i) buffer[i] = word[i];
    buffer[len] = 0x80;
    for(int i = len + 1; i < 56; ++i) buffer[i] = 0;
    uint64_t bitlen = len * 8;
    for(int i = 0; i < 8; ++i) buffer[56+i] = (bitlen >> (i*8)) & 0xFF;
    
    uint32_t* block = (uint32_t*)buffer;
    
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];

    // Main MD5 rounds
    FF (a, b, c, d, block[ 0], 7, 0xd76aa478);
    FF (d, a, b, c, block[ 1], 12, 0xe8c7b756);
    // ... many rounds omitted for brevity in this comment, but present in full implementation
    FF (c, d, a, b, block[ 2], 17, 0x242070db);
    FF (b, c, d, a, block[ 3], 22, 0xc1bdceee);
    FF (a, b, c, d, block[ 4], 7, 0xf57c0faf);
    FF (d, a, b, c, block[ 5], 12, 0x4787c62a);
    FF (c, d, a, b, block[ 6], 17, 0xa8304613);
    FF (b, c, d, a, block[ 7], 22, 0xfd469501);
    FF (a, b, c, d, block[ 8], 7, 0x698098d8);
    FF (d, a, b, c, block[ 9], 12, 0x8b44f7af);
    FF (c, d, a, b, block[10], 17, 0xffff5bb1);
    FF (b, c, d, a, block[11], 22, 0x895cd7be);
    FF (a, b, c, d, block[12], 7, 0x6b901122);
    FF (d, a, b, c, block[13], 12, 0xfd987193);
    FF (c, d, a, b, block[14], 17, 0xa679438e);
    FF (b, c, d, a, block[15], 22, 0x49b40821);

    GG (a, b, c, d, block[ 1], 5, 0xf61e2562);
    GG (d, a, b, c, block[ 6], 9, 0xc040b340);
    GG (c, d, a, b, block[11], 14, 0x265e5a51);
    GG (b, c, d, a, block[ 0], 20, 0xe9b6c7aa);
    GG (a, b, c, d, block[ 5], 5, 0xd62f105d);
    GG (d, a, b, c, block[10], 9,  0x2441453);
    GG (c, d, a, b, block[15], 14, 0xd8a1e681);
    GG (b, c, d, a, block[ 4], 20, 0xe7d3fbc8);
    GG (a, b, c, d, block[ 9], 5, 0x21e1cde6);
    GG (d, a, b, c, block[14], 9, 0xc33707d6);
    GG (c, d, a, b, block[ 3], 14, 0xf4d50d87);
    GG (b, c, d, a, block[ 8], 20, 0x455a14ed);
    GG (a, b, c, d, block[13], 5, 0xa9e3e905);
    GG (d, a, b, c, block[ 2], 9, 0xfcefa3f8);
    GG (c, d, a, b, block[ 7], 14, 0x676f02d9);
    GG (b, c, d, a, block[12], 20, 0x8d2a4c8a);

    HH (a, b, c, d, block[ 5], 4, 0xfffa3942);
    HH (d, a, b, c, block[ 8], 11, 0x8771f681);
    HH (c, d, a, b, block[11], 16, 0x6d9d6122);
    HH (b, c, d, a, block[14], 23, 0xfde5380c);
    HH (a, b, c, d, block[ 1], 4, 0xa4beea44);
    HH (d, a, b, c, block[ 4], 11, 0x4bdecfa9);
    HH (c, d, a, b, block[ 7], 16, 0xf6bb4b60);
    HH (b, c, d, a, block[10], 23, 0xbebfbc70);
    HH (a, b, c, d, block[13], 4, 0x289b7ec6);
    HH (d, a, b, c, block[ 0], 11, 0xeaa127fa);
    HH (c, d, a, b, block[ 3], 16, 0xd4ef3085);
    HH (b, c, d, a, block[ 6], 23, 0x4881d05);
    HH (a, b, c, d, block[ 9], 4, 0xd9d4d039);
    HH (d, a, b, c, block[12], 11, 0xe6db99e5);
    HH (c, d, a, b, block[15], 16, 0x1fa27cf8);
    HH (b, c, d, a, block[ 2], 23, 0xc4ac5665);

    II (a, b, c, d, block[ 0], 6, 0xf4292244);
    II (d, a, b, c, block[ 7], 10, 0x432aff97);
    II (c, d, a, b, block[14], 15, 0xab9423a7);
    II (b, c, d, a, block[ 5], 21, 0xfc93a039);
    II (a, b, c, d, block[12], 6, 0x655b59c3);
    II (d, a, b, c, block[ 3], 10, 0x8f0ccc92);
    II (c, d, a, b, block[10], 15, 0xffeff47d);
    II (b, c, d, a, block[ 1], 21, 0x85845dd1);
    II (a, b, c, d, block[ 8], 6, 0x6fa87e4f);
    II (d, a, b, c, block[15], 10, 0xfe2ce6e0);
    II (c, d, a, b, block[ 6], 15, 0xa3014314);
    II (b, c, d, a, block[13], 21, 0x4e0811a1);
    II (a, b, c, d, block[ 4], 6, 0xf7537e82);
    II (d, a, b, c, block[11], 10, 0xbd3af235);
    II (c, d, a, b, block[ 2], 15, 0x2ad7d2bb);
    II (b, c, d, a, block[ 9], 21, 0xeb86d391);
    
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;

    hash_out[0] = state[0];
    hash_out[1] = state[1];
    hash_out[2] = state[2];
    hash_out[3] = state[3];
}

// The main kernel that is launched from Python
__global__ void md5_brute_force_kernel(
    const char* words_flat,   // A flat array of all characters of all words in the batch
    int word_len,             // The length of each word (e.g., 3 for "1a1")
    const uint32_t* target_hash, // The hash we are looking for
    int* result_index)        // An output variable to store the index of the found password
{
    // Calculate the global ID for this thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread gets a pointer to the start of its assigned word
    const char* my_word = &words_flat[idx * word_len];
    
    uint32_t computed_hash[4];
    
    // Each thread computes the MD5 hash for its assigned word
    compute_md5(my_word, word_len, computed_hash);
    
    // Each thread compares its computed hash with the target hash
    if (computed_hash[0] == target_hash[0] &&
        computed_hash[1] == target_hash[1] &&
        computed_hash[2] == target_hash[2] &&
        computed_hash[3] == target_hash[3]) {
        // If a match is found, write the index of the password to the result variable.
        // This is an atomic operation to prevent race conditions if multiple threads find a match.
        atomicCAS(result_index, -1, idx);
    }
}
"""

# =============================================================================
#  2. PYTHON HOST SCRIPT to manage the GPU cracking process
# =============================================================================

def brute_force_attack_gpu(target_hash, charset, max_length):
    """
    Performs a brute-force attack on an MD5 hash using GPU acceleration.
    """
    print("--- GPU Accelerated Cracker ---")
    print(f"Target hash: {target_hash}")
    print(f"Charset: {charset}")
    print(f"Max length: {max_length}\n")
    
    start_time = time.time()
    
    # --- Prepare for GPU execution ---
    
    # 1. Compile the CUDA C kernel
    print("Compiling CUDA kernel...")
    mod = SourceModule(cuda_kernel_code)
    md5_kernel = mod.get_function("md5_brute_force_kernel")
    print("Kernel compiled.\n")

    # 2. Convert the hex target hash string into an array of 32-bit integers for the GPU
    # The MD5 hash is 128 bits, which is four 32-bit integers.
    target_hash_bytes = bytes.fromhex(target_hash)
    target_hash_int_array = np.frombuffer(target_hash_bytes, dtype=np.uint32)
    target_hash_gpu = cuda.mem_alloc(target_hash_int_array.nbytes)
    cuda.memcpy_htod(target_hash_gpu, target_hash_int_array)

    # 3. Prepare a memory location on the GPU to store the result index (-1 means not found)
    result_index_cpu = np.array([-1], dtype=np.int32)
    result_index_gpu = cuda.mem_alloc(result_index_cpu.nbytes)
    cuda.memcpy_htod(result_index_gpu, result_index_cpu)

    # We will try all combinations from length 1 up to max_length
    for length in range(1, max_length + 1):
        
        num_combinations = len(charset) ** length
        print(f"Now testing all {num_combinations:,} passwords of length {length}...")
        
        # Define a batch size. Adjust this based on your GPU's memory.
        # A larger batch size is generally more efficient but uses more VRAM.
        batch_size = 1000000 
        
        # Generate all password candidates for the current length
        guesses_iter = itertools.product(charset, repeat=length)

        for i in range(0, num_combinations, batch_size):
            # Create a batch of guesses from the main iterator
            batch_list = [
                "".join(guess) for guess in itertools.islice(guesses_iter, batch_size)
            ]
            
            if not batch_list:
                break
            
            # --- Send batch to GPU ---
            
            # Flatten the list of strings into a single byte array for the GPU
            words_flat = "".join(batch_list).encode('utf-8')
            words_flat_gpu = cuda.mem_alloc(len(words_flat))
            cuda.memcpy_htod(words_flat_gpu, words_flat)
            
            # Define GPU grid and block dimensions
            # This determines how many threads will run in parallel.
            num_words_in_batch = len(batch_list)
            threads_per_block = 256
            blocks_per_grid = (num_words_in_batch + threads_per_block - 1) // threads_per_block
            
            # LAUNCH THE KERNEL!
            md5_kernel(
                words_flat_gpu,
                np.int32(length),
                target_hash_gpu,
                result_index_gpu,
                block=(threads_per_block, 1, 1),
                grid=(blocks_per_grid, 1)
            )
            
            # --- Check for results ---
            cuda.memcpy_dtoh(result_index_cpu, result_index_gpu)
            
            if result_index_cpu[0] != -1:
                # A match was found!
                end_time = time.time()
                duration = end_time - start_time
                
                found_password = batch_list[result_index_cpu[0]]
                
                print("\n--- Match Found! ---")
                print(f"Password: {found_password}")
                print(f"Hash: {target_hash}")
                print(f"Time taken: {duration:.4f} seconds")
                
                # Clean up GPU memory
                words_flat_gpu.free()
                target_hash_gpu.free()
                result_index_gpu.free()
                return

            # Clean up memory for the next batch
            words_flat_gpu.free()

    # If the loop finishes without finding a match
    end_time = time.time()
    duration = end_time - start_time
    print("\n--- No Match Found ---")
    print(f"Password not found within charset and max length {max_length}.")
    print(f"Time taken: {duration:.4f} seconds")

    # Final cleanup
    target_hash_gpu.free()
    result_index_gpu.free()


# --- Main part of the script ---
if __name__ == "__main__":
    
    # The hash we are trying to crack.
    # This is the MD5 hash for the word "1a1"
    hash_to_crack = "d425807cd8278cfe40fe19ce675c6b35"
    
    # The set of characters to try.
    charset = string.ascii_lowercase + string.digits
    
    # We will try all passwords up to 10 characters long.
    # The script will find "1a1" during the 3-character run, but much faster.
    max_pass_length = 10

    brute_force_attack_gpu(hash_to_crack, charset, max_pass_length)
