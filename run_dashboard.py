"""
Dashboard Launcher
Easy way to start the Adaptive FinTech Dashboard
"""
import subprocess
import sys
import os

def main():
    print("="*70)
    print("  🧠 ADAPTIVE FINTECH - CONTINUOUS LEARNING DASHBOARD")
    print("="*70)
    print("\nStarting dashboard...")
    print("\n📡 Dashboard will open at: http://localhost:8501")
    print("🔄 Features: Real-time updates, model specialization, online learning")
    print("\n" + "="*70)
    
    # Get the path to the dashboard
    dashboard_path = os.path.join(os.path.dirname(__file__), 'dashboard', 'adaptive_ui.py')
    
    # Run streamlit
    try:
        subprocess.run([
            sys.executable, '-m', 'streamlit', 'run', 
            dashboard_path,
            '--server.port=8501',
            '--server.headless=true',
            '--browser.gatherUsageStats=false'
        ])
    except KeyboardInterrupt:
        print("\n\n✅ Dashboard stopped.")
    except Exception as e:
        print(f"\n❌ Error starting dashboard: {e}")
        print("\nTry running manually:")
        print(f"  streamlit run {dashboard_path}")

if __name__ == "__main__":
    main()

