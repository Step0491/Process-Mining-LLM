import subprocess
import sys
import os

def run_python_script(script_name):
    """Executes a python script and monitors for success."""
    print(f"\n" + "="*50)
    print(f"EXECUTING: {script_name}")
    print("="*50 + "\n")
    
    try:
        # Run the script using the current Python interpreter
        result = subprocess.run([sys.executable, script_name], check=True)
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ ERROR: {script_name} failed with return code {e.returncode}")
        return False
    except FileNotFoundError:
        print(f"\n❌ ERROR: {script_name} not found in the current directory.")
        return False

def main():
    # Step 1: Generate Reports and Graphs
    # This must run first to create 'process_mining_log.txt' and image folders
    if not run_python_script("pm4py.py"):
        print("\nAborting: PM4Py script failed. LLM Assistant cannot start without logs.")
        sys.exit(1)

    # Step 2: Verify log exists before starting LLM
    if not os.path.exists("process_mining_log.txt"):
        print("\n❌ ERROR: 'process_mining_log.txt' was not generated. Check pm4py.py logic.")
        sys.exit(1)

    # Step 3: Start the LLM Assistant
    # This script enters a real-time loop and requires the previously generated log
    run_python_script("llm.py")

if __name__ == "__main__":
    main()