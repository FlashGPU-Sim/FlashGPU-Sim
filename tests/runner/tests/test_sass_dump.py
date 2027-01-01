"""Per-run decode-dump contracts, with CUDA tool calls mocked."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[3] / 'src/gpgpu-sim/flash/sass/tools'
SPEC = importlib.util.spec_from_file_location('sass_dump', TOOLS / 'dump_kernel_sassir.py')
DUMP = importlib.util.module_from_spec(SPEC)
sys.path.insert(0, str(TOOLS))
try:
    SPEC.loader.exec_module(DUMP)
    import cubit_to_sassir as CUBIT_EXPORT
finally:
    sys.path.pop(0)


class SassDumpTest(unittest.TestCase):
    @staticmethod
    def cubin(sm, kernel='k', flags=0):
        """Minimal CUDA ELF64 with a real section table and target SM flags."""
        names = f'\0.shstrtab\0.text.{kernel}\0'.encode()
        data = bytearray(64 + 3 * 64)
        data[:7] = b'\x7fELF\x02\x01\x01'
        struct.pack_into('<HHI', data, 16, 2, 190, 1)  # ET_EXEC, EM_CUDA
        struct.pack_into('<Q', data, 40, 64)
        struct.pack_into('<I', data, 48, sm | flags)
        struct.pack_into('<HHHHHH', data, 52, 64, 0, 0, 64, 3, 1)
        struct.pack_into('<IIQQQQ', data, 128, 1, 3, 0, 0, len(data), len(names))
        struct.pack_into('<IIQQQQ', data, 192, 11, 1, 0, 0, len(data), 0)
        return bytes(data) + names

    def select_cubin(self, images, arch, handle=1, reported_sm=None):
        # Only external CUDA commands are replaced. Selection and ELF parsing
        # use the production path; names deliberately carry no architecture.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def run_tool(command, *, cwd=None):
                if command[1] == '--list-elf':
                    return '\n'.join(f'ELF file {i}: {name}'
                                     for i, name in enumerate(images, 1))
                self.assertEqual(command[1], '--extract-elf')
                (cwd / command[2]).write_bytes(images[command[2]][0])
                return ''

            def export(cubin, kernels, requested, nvdisasm, cuobjdump, output):
                sm = struct.unpack_from('<I', cubin.read_bytes(), 48)[0] & 0xff
                self.assertEqual(requested, f'sm{sm}',
                                 'wrong-architecture cubin reached export')
                output.write(images[cubin.name][1])
                return 1, 0

            def nvdisasm(tool, cubin):
                sm = (reported_sm if reported_sm is not None else
                      struct.unpack_from('<I', cubin.read_bytes(), 48)[0] & 0xff)
                return [{'SM': {'version': {'major': sm // 10, 'minor': sm % 10}}}]

            with patch.object(DUMP, 'run_tool', side_effect=run_tool), \
                 patch.object(DUMP, 'run_nvdisasm', side_effect=nvdisasm), \
                 patch.object(DUMP, 'export', side_effect=export):
                return DUMP.extract_kernel_cubin(
                    root / 'cuobjdump', root / 'binary', 'k', handle,
                    arch, root / 'nvdisasm', root).name

    def test_multi_arch_selection_ignores_fatbin_order(self):
        images = {'first.cubin': (self.cubin(90), 'hopper'),
                  'second.cubin': (self.cubin(120), 'blackwell')}
        for arch, expected in [('sm90', 'first.cubin'), ('sm120', 'second.cubin')]:
            for handle in (0, 1, 2, 99):
                with self.subTest(arch=arch, handle=handle):
                    self.assertEqual(self.select_cubin(images, arch, handle), expected)

    def test_blackwell_datacenter_selection(self):
        images = {'b200.cubin': (self.cubin(100), 'b200'),
                  'b300.cubin': (self.cubin(103), 'b300')}
        for arch, name in [('sm100', 'b200.cubin'), ('sm103', 'b300.cubin')]:
            with self.subTest(arch=arch):
                self.assertEqual(self.select_cubin(images, arch), name)

    def test_only_wrong_architecture_does_not_select_kernel(self):
        with self.assertRaisesRegex(RuntimeError, 'sm90'):
            self.select_cubin({'other.cubin': (self.cubin(120), 'other')}, 'sm90')

    def test_matching_architecture_still_requires_kernel(self):
        images = {'first.cubin': (self.cubin(90, kernel='another'), 'unused'),
                  'second.cubin': (self.cubin(120), 'other')}
        with self.assertRaisesRegex(RuntimeError, 'sm90'):
            self.select_cubin(images, 'sm90')

    def test_same_architecture_duplicates_remain_checked(self):
        images = {'first.cubin': (self.cubin(90), 'same'),
                  'second.cubin': (self.cubin(90), 'same'),
                  'third.cubin': (self.cubin(120), 'other')}
        self.assertEqual(self.select_cubin(images, 'sm90', 2), 'second.cubin')
        images['second.cubin'] = (self.cubin(90), 'different')
        with self.assertRaisesRegex(RuntimeError, 'differing definitions'):
            self.select_cubin(images, 'sm90')

    def test_architecture_comes_from_decoder_not_elf_flags(self):
        # CUDA 13.4 ABI 8 uses different e_flags from older CUDA cubins.
        # These flags were observed on an actual SM90 image; trust JSON metadata.
        images = {'only.cubin': (self.cubin(4, flags=0x5005a00), 'same')}
        self.assertEqual(self.select_cubin(images, 'sm90', reported_sm=90), 'only.cubin')

    def test_decoder_architecture_metadata_must_be_valid(self):
        for document in ([], [None], [{}], [{'SM': {'version': {}}}],
                         [{'SM': {'version': {'major': '9', 'minor': 0}}}]):
            with self.subTest(document=document), self.assertRaises(RuntimeError):
                DUMP.nvdisasm_sm(document)

    def test_decoder_rejects_truncated_header_and_partial_parameter_bank(self):
        decoder = sys.modules['nvdisasm_to_sassir']
        self.assertIs(CUBIT_EXPORT.elf64_sections, decoder.elf64_sections)
        self.assertIs(CUBIT_EXPORT.instructions, decoder.raw_instructions)
        with self.assertRaisesRegex(ValueError, 'truncated ELF header'):
            decoder.elf64_sections(b'\x7fELF')
        heading = '.nv.info.k\n'
        records = (
            '\tEIATTR_CBANK_PARAM_SIZE\n\tValue: 0x0\n',
            '\tEIATTR_PARAM_CBANK\n\tValue: 0x0 0x210\n',
        )
        for record in records:
            with self.subTest(record=record), self.assertRaisesRegex(
                    RuntimeError, 'incomplete kernel parameter bank'):
                decoder.parse_kernel_abi(heading + record, 'k', 'sm90')
        self.assertEqual(decoder.parse_kernel_abi(heading, 'k', 'sm90'),
                         decoder.KernelAbi(0x210, 0, []))
        self.assertEqual(decoder.parse_kernel_abi(heading + ''.join(records),
                                                'k', 'sm90'),
                         decoder.KernelAbi(0x210, 0, []))

    def test_cli_resolves_tools_before_extraction_changes_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name in ('binary', 'nvdisasm', 'cuobjdump'):
                (root / name).touch()
            args = SimpleNamespace(
                binary=Path(os.path.relpath(root / 'binary')),
                nvdisasm=Path(os.path.relpath(root / 'nvdisasm')),
                cuobjdump=Path(os.path.relpath(root / 'cuobjdump')),
                output=root / "k.sassir", kernel='k', fatbin_handle=1, arch='sm90')
            with patch.object(DUMP, 'parse_args', return_value=args), \
                 patch.object(DUMP, 'extract_kernel_cubin', return_value=root / 'k.cubin') as extract, \
                 patch.object(DUMP, 'dump_sassir', return_value=root / 'k.sassir') as populate, \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(DUMP.main(), 0)
            self.assertEqual(extract.call_args.args[0], root / 'cuobjdump')
            self.assertEqual(extract.call_args.args[5], root / 'nvdisasm')
            self.assertEqual(populate.call_args.args[3], root / 'nvdisasm')
            self.assertEqual(populate.call_args.args[4], root / 'cuobjdump')

    def test_failed_decode_never_publishes_or_leaves_temporary_output(self):
        def export_unknown(*args):
            args[-1].write('partial output')
            return 3, 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(DUMP, 'export', side_effect=export_unknown):
                with self.assertRaises(RuntimeError):
                    DUMP.dump_sassir(root / 'k', 'k', 'sm90', root / 'nv', root / 'cu', root / 'k.sassir')
            self.assertFalse(any(p.is_file() for p in root.rglob('*')))

    def test_existing_dump_is_regenerated_not_reused(self):
        def export_known(*args):
            args[-1].write('fresh decode')
            return 3, 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / 'k.sassir'
            destination.write_text('existing decode')
            with patch.object(DUMP, 'export', side_effect=export_known) as export:
                result = DUMP.dump_sassir(root / 'k', 'k', 'sm90', root / 'nv', root / 'cu', destination)
            self.assertEqual(result, destination)
            export.assert_called_once()
            self.assertEqual(destination.read_text(), 'fresh decode')




class RequiredClusterMetadataTest(unittest.TestCase):
    def test_scoped_presence_and_compiled_dimensions(self):
        parse = sys.modules['nvdisasm_to_sassir'].parse_required_cluster
        record = "\tEIATTR_CTA_PER_CLUSTER\n\tFormat: EIFMT_SVAL\n\tValue: 0x2 1 1\n"
        text = ".nv.info.k\n\tEIATTR_EXPLICIT_CLUSTER\n" + record + ".nv.info.other\n"
        self.assertEqual(parse(text, 'k'), (2, 1, 1))
        self.assertIsNone(parse(text, 'other'))
        self.assertIsNone(parse('.nv.info.k\n' + record, 'k'))

    def test_rejects_missing_duplicate_zero_and_overflow(self):
        parse = sys.modules['nvdisasm_to_sassir'].parse_required_cluster
        prefix = '.nv.info.k\n\tEIATTR_EXPLICIT_CLUSTER\n'
        record = "\tEIATTR_CTA_PER_CLUSTER\n\tFormat: EIFMT_SVAL\n\tValue: {}\n"
        for body in ['', record.format('0 1 1'), record.format('-1 1 1'),
                     record.format('4294967296 1 1'), record.format('65536 65536 1'),
                     record.format('2 1 1') * 2]:
            with self.subTest(body=body), self.assertRaises(RuntimeError):
                parse(prefix + body, 'k')

if __name__ == '__main__':
    unittest.main()
