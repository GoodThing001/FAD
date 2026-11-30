"""Current v2 packet and separated return stores; no model imports."""
from . import binding
from .records import TAG, TASK, PENDING, FINAL_CSV, FIELDS, ReturnError, now, read, write, table, csv_text, write_csv, load_current


class Context:
    def __init__(self, root, require_protocol=False):
        self.root = root
        self.run = root / 'runs' / TAG
        self.cp = self.run / 'checkpoints'
        self.out = root / 'reports' / TAG
        self.store = self.cp / 'label_returns_v2'
        self.binding = read(self.cp / 'protocol_binding.json')
        self.protocol = self.binding['protocol_id']
        if require_protocol and (self.protocol == PENDING or self.binding['approved_protocols'] != [self.protocol]):
            raise ReturnError('REAL_APPROVED_PROTOCOL_REQUIRED')
        self.identity = binding.validate_dataset(root)
        binding.require_frozen(root, self.cp)
        binding.validate_current_packet(self.cp, self.binding)
        binding.require_parked(root, self.protocol)
        self.candidates = binding.validate_candidates(root)
        self.by_id = {r['candidate_id']: r for r in self.candidates}
        self.R = {r['candidate_id'] for r in read(self.out / 'main/R100_frozen.json')['rows']}
        if len(self.R) != 100:
            raise ReturnError('FROZEN_R_IDENTITY_INVALID')

    def public_state(self):
        path = self.store / 'state.json'
        if path.exists():
            state = read(path)
            if state['received_total'] and state['protocol_id'] != self.protocol:
                raise ReturnError('RETURN_PROTOCOL_CHANGED')
            return dict(state, protocol_id=self.protocol)
        return {'batch_id': TAG, 'protocol_id': self.protocol, 'received_total': 0,
                'pending_total': 1000, 'nonR_received': 0, 'R_sealed_received': 0,
                'receipt_sequence': 0, 'model_calls_added': 0, 'measurement_submissions': 0}

    def initialize(self):
        for group in ('nonR', 'sealed_R', 'receipts'):
            (self.store / group).mkdir(parents=True, exist_ok=True)
        for group in ('nonR', 'sealed_R'):
            path = self.store / group / 'current.json'
            if not path.exists():
                write(path, {})
        write(self.store / 'state.json', self.public_state())


def prepare(root):
    binding.bind_protocol(root)
    ctx = Context(root)
    ctx.initialize()
    return {'status': 'PREPARED_V2', 'batch_id': TAG, 'protocol_id': ctx.protocol,
            'final_candidate_csv': str(root / FINAL_CSV), 'candidate_count': 1000,
            'nonR_count': 900, 'R_count': 100,
            'handoff_directory': str(ctx.cp / ctx.binding['handoff_directory']),
            'return_template': str(ctx.cp / ctx.binding['handoff_directory'] / 'labels_return_template.csv'),
            'model_calls_added': 0, 'measurement_submissions': 0}
