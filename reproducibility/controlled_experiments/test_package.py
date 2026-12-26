"""Non-training tests: source hashes, protocol, numerical summaries and verifier."""
import tempfile, unittest, math, zipfile, struct, hashlib
from pathlib import Path
from protocol import *
from verify_results import check_batch_archive, close
class Tests(unittest.TestCase):
    def test_sources(self):
        verified_sources(Path(__file__).parent/'source')
    def test_archived_source_isolation(self):
        source=(Path(__file__).parent/'source'/'train_family_pinn.py').read_text(encoding='utf8')
        prefix,marker,_=source.partition('HELD = []')
        self.assertTrue(marker)
        self.assertEqual(prefix.count('torch.zeros(depth, 4)'),1)
        self.assertEqual(prefix.count('torch.softmax(self.w[k], 0)'),1)
        patched=prefix.replace('torch.zeros(depth, 4)','torch.zeros(depth, 9)').replace('torch.softmax(self.w[k], 0)','torch.softmax(self.w[k][:4], 0)')
        compile(patched,'archive_prefix','exec')
        self.assertNotIn('opt.step()',patched)
    def test_import_never_trains(self):
        import run_revision
        self.assertNotIn('torch',run_revision.__dict__)
    def test_component_check(self):
        c=[[0.1,0.2,0.3,0.4] for _ in range(7)]
        s=[sum(r[i] for r in c) for i in range(4)]
        check_components({'components_by_domain':c,'component_sums':s,'objective':sum(s)})
        with self.assertRaises(ValueError): check_components({'components_by_domain':c,'component_sums':s,'objective':0})
    def test_paired_summary(self):
        inputs=[]
        for i,seed in enumerate(SEEDS):
            for j,arm in enumerate(ARMS):
                e={k:float(1+i+j) for k in DOMAINS}
                e.update(mean_train7=1.+i+j,mean_radius_transfer5=1.+i+j,mean_transfer6=1.+i+j)
                inputs.append(dict(seed=seed,arm=arm,common_linear_init_sha256=str(seed),batch_sha256=[[str(seed)]],evaluation_sha256='example',errors_percent=e))
        a,b,c=paired_summary(inputs)
        self.assertEqual((len(a),len(b),len(c)),(18,18,21))
        self.assertEqual(c[0]['mean_difference_pp'],1.)
        self.assertEqual(c[-1]['mean_difference_pp'],0.)
        inputs[0]['batch_sha256']='bad'
        with self.assertRaises(ValueError):paired_summary(inputs)
    def test_batch_verifier(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'b.npz';x=np.arange(128,dtype='<f8').reshape(32,4)
            np.savez_compressed(p,**{f'b00_d{j:02d}':x for j in range(7)})
            h=hashlib.sha256(x.tobytes()).hexdigest()
            check_batch_archive(p,[[h]*7],32)
            with self.assertRaises(ValueError): check_batch_archive(p,[['bad']*7],32)
    def test_result_validator_fixture(self):
        import numpy as np
        from verify_results import validate
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            dump(root/'baseline_check.json',{'passed':True})
            dump(root/'instrumentation_checks.json',{'passed':True})
            x=np.zeros((32,4),dtype='<f8')
            h=hashlib.sha256(x.tobytes()).hexdigest()
            digests=[[h]*7 for _ in range(3)]
            vals={f'b{i:02d}_d{j:02d}':x for i in range(3) for j in range(7)}
            np.savez_compressed(root/'full_batches.npz',**vals)
            np.savez_compressed(root/'paired_batches_seed42.npz',**vals)
            completed=[]
            for arm in [*ARMS,'full']:
                name='full_seed42' if arm=='full' else 'ablation_42_'+arm
                completed.append(name)
                f=root/name;f.mkdir()
                errors={k:1.0 for k in DOMAINS};errors.update(mean_train7=1.0,mean_radius_transfer5=1.,mean_transfer6=1.)
                dump(f/'result.json',dict(seed=42,arm=arm,smoke=True,config=SMOKE,errors_percent=errors,selected_block=1,best_validation_fraction=.1,adam_steps=3,lbfgs_blocks=1,lbfgs_iterations=2,closure_calls=2,stored_parameters=84657,optimizer_parameters=84612 if arm=='D1_F4' else 84657,evaluation_sha256=SOURCE_HASHES['A_evaluation_points.npz'],common_linear_init_sha256='same',batch_sha256=digests))
                base=dict(objective=28.,components_by_domain=[[1.]*4 for _ in range(7)],component_sums=[7.]*4)
                for i in range(3):
                    append(f/'loss_events.jsonl',dict(event='adam_pre_update',completed_updates=i,**base))
                    if i in (1,2):append(f/'loss_events.jsonl',dict(event='adam_post_update',completed_updates=i+1,checkpoint=f'adam_{i+1}.pt',**base))
                for i in range(1,3):append(f/'loss_events.jsonl',dict(event='lbfgs_closure',block=1,closure_call=i,call_in_block=i,batch=2,**base))
                append(f/'loss_events.jsonl',dict(event='lbfgs_block_end',block=1,iterations=2,closure_calls=2,batch=2,validation_fraction=.1,loss_start=28.,selected=True,checkpoint='lbfgs_1.pt',**base))
                for cp in ['initial.pt','best.pt','last.pt','adam_2.pt','adam_3.pt','lbfgs_1.pt']:
                    with zipfile.ZipFile(f/cp,'w') as z:z.writestr('synthetic_test_fixture','Not a model')
            dump(root/'STATUS.json',dict(status='SMOKE_COMPLETE',mode='smoke',smoke=True,completed=completed))
            self.assertEqual(validate(root,manifest=False)['runs_verified'],7)
            # Intentional corruption must fail.
            r=rows(root/'full_seed42'/'loss_events.jsonl')
            r[0]['objective']=0.
            p=root/'full_seed42'/'loss_events.jsonl';p.unlink()
            for e in r:append(p,e)
            with self.assertRaises(ValueError):validate(root,manifest=False)
    def test_schedule(self):
        self.assertEqual(FULL['adam'],2000);self.assertEqual(FULL['blocks']*FULL['lbfgs'],9000)
        self.assertEqual(REDUCED['adam'],300);self.assertEqual(REDUCED['blocks']*REDUCED['lbfgs'],100)
        self.assertEqual(len(ARMS)*len(SEEDS),18)
        p4=math.exp(2)/(math.exp(2)+3);s9=2+math.log(8/3)
        close(p4,math.exp(s9)/(math.exp(s9)+8))
if __name__=='__main__':unittest.main(verbosity=2)
