"""Small matched matrix, generated before compilation and sealed with binaries."""
import json
from pathlib import Path


def generate(out):
    out = Path(out)
    controls = []
    def add(mode, shape=0, group=1, depth=1, wait=0, gap=0):
        controls.append(dict(case=len(controls), mode=mode, shape=shape,
                             group=group, depth=depth, wait=wait, gap=gap))
    for group in (1, 2):
        for gap in (0, 16): add(0, group=group, gap=gap)
    for wait in (0, 1, 2, 3): add(1, wait=wait)
    for wait in (0, 1): add(2, wait=wait)
    for group in (1, 2):
        for wait in (0, 1):
            for gap in (0, 16): add(3, group=group, wait=wait, gap=gap)
    for group in (1, 2):
        for shape in (0, 1, 2):
            for depth in (1, 2, 4, 8): add(4, shape, group, depth)
            for depth in (1, 8): add(4, shape, group, depth, 1)
            if shape != 2:
                for depth in (1, 8): add(4, shape, group, depth, 0, 16)
    text = ['void dispatch(unsigned id,unsigned n) {\n']
    for c in controls:
        args = ','.join(str(c[k]) for k in ('mode', 'shape', 'group', 'depth', 'wait', 'gap'))
        text.append(f"  if (id == {c['case']}) {{ launch<{args}>(id,n); return; }}\n")
    text.append('  std::exit(1);\n}\n')
    (out / 'control_generated.cuh').write_text(''.join(text))
    (out / 'control-cases.json').write_text(json.dumps(controls, indent=2) + '\n')

    stores, header = [], []
    form = 0
    for words in (8, 16, 32, 64):
        regs = '{' + ','.join(f'v{k}' for k in range(words)) + '}'
        for depth in (1, 4, 8):
            for each in (False, True):
                mode = 3 if each else 2
                code = ['{', f'.reg .b32 v<{words}>;', '.reg .b32 i,addr,bad;',
                        '.reg .pred p,q;', '.reg .b64 start,stop;',
                        'mov.u32 i,0; mov.u32 bad,0;']
                # Unknown-to-ptxas operands stay in registers across iterations.
                # Literal vectors are otherwise rematerialized inside every
                # iteration, measuring dozens of MOVs instead of STTM service.
                code += [f'tcgen05.ld.sync.aligned.32x32b.x{words}.b32 {regs},[%2];',
                         'tcgen05.wait::ld.sync.aligned;']
                code += [f'not.b32 v{k},v{k};' for k in range(words)]
                code += ['mov.u64 start,%%clock64;', 'loop:', '.pragma "nounroll";']
                for d in range(depth):
                    code += [f'add.u32 addr,%2,{d * words};',
                             f'tcgen05.st.sync.aligned.32x32b.x{words}.b32 [addr],{regs};']
                    if each: code += ['tcgen05.wait::st.sync.aligned;']
                if not each: code += ['tcgen05.wait::st.sync.aligned;']
                code += ['add.u32 i,i,1; setp.lt.u32 p,i,%3; @p bra loop;',
                         'mov.u64 stop,%%clock64; sub.u64 %0,stop,start;']
                for d in range(depth):
                    code += [f'add.u32 addr,%2,{d * words};',
                             f'tcgen05.ld.sync.aligned.32x32b.x{words}.b32 {regs},[addr];',
                             'tcgen05.wait::ld.sync.aligned;']
                    code += [f'setp.ne.u32 q,v{k},0xffffffff; @q add.u32 bad,bad,1;' for k in range(words)]
                code += ['mov.u32 %1,bad;', '}']
                literal = '\n'.join('    ' + json.dumps(line + '\n') for line in code)
                header += [f'template <> __device__ void timed<{form},{mode}>(unsigned base,unsigned n,unsigned long long &cycles,unsigned &errors) {{\n',
                           '  asm volatile(\n' + literal + '\n    : "=&l"(cycles),"=r"(errors) : "r"(base),"r"(n) : "memory");\n}\n']
                for warps in (1, 4):
                    stores.append(dict(case=len(stores), form=form, mode=mode, shape='32x32b',
                                       words=words, depth=depth, wait_each=each, warps=warps))
            form += 1
    header.append('void dispatch(unsigned id,unsigned n,bool list) {\n')
    for c in stores:
        header.append(f"  if (list || id == {c['case']}) launch<{c['form']},{c['mode']},false>({c['case']},n,{c['warps']},list);\n")
    header.append('}\n')
    (out / 'tmem_generated.cuh').write_text(''.join(header))
    (out / 'store-cases.json').write_text(json.dumps(stores, indent=2) + '\n')
    return controls, stores
