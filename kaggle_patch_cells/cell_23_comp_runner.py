if not FAST_COMMIT:
    def run(cmd, env=None):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        for line in proc.stdout:
            if not re.search(r'Warning|warn', line):
                print(line, end='')
        return proc.wait()

    COMP_W = 0.0
    _comp_rc = run([sys.executable, '-u', 'fast_comp_stack.py', '--data', DATA, '--prefit', PREFIT, '--budget_s', '660'])
    if _comp_rc == 0 and os.path.exists('/kaggle/working/comp_meta.json') and os.path.exists('/kaggle/working/comp_logit.npy'):
        _cmeta = json.load(open('/kaggle/working/comp_meta.json'))
        COMP_W = 0.14 if _cmeta.get('gpu_encoders', 0) > 0 else 0.06
    print(f'fast comp stack rc={_comp_rc}, COMP_W={COMP_W}', flush=True)