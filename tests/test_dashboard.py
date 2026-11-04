"""Behavioral checks using synthetic audio, without opening audio hardware."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import unittest
import stat
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PyQt5 import QtCore, QtWidgets

import fred_pdm_K_12 as d


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d.prepare_qt_plugins()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.app.setStyleSheet(d.APP_QSS)

    def setUp(self):
        self.audio_stop = patch.object(d.sd, "stop")
        self.audio_stop.start()
        with patch.object(d.AudioEngine, "list_devices", return_value=[]):
            self.w = d.Dashboard()
        self.w.timer.stop()

    def tearDown(self):
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()
        self.audio_stop.stop()

    def start_synth(self, index=1):
        self.w.synth_inject_cb.setChecked(False)
        self.w.synth_combo.setCurrentIndex(index)
        self.w.engine._stop_synth_timer()
        self.feed(5)

    def feed(self, blocks=1):
        for _ in range(blocks):
            self.w.engine._synth_tick()
        self.w._update_plots()

    def test_idle_and_live_controls(self):
        for control in (self.w.baseline_btn, self.w.record_btn,
                        self.w.play_raw_btn, self.w.play_flt_btn):
            self.assertFalse(control.isEnabled())
        self.start_synth()
        self.assertTrue(self.w.baseline_btn.isEnabled())
        self.assertTrue(self.w.record_btn.isEnabled())
        self.assertFalse(self.w.play_raw_btn.isEnabled())
        self.assertTrue(self.w.start_btn.isChecked())
        self.assertIn("Healthy motor", self.w.source_status.text())

    def test_stop_resume_and_no_microphone_fallback(self):
        self.start_synth(2)
        self.w.start_btn.click()
        self.assertFalse(self.w.engine.is_running)
        self.assertEqual(self.w.synth_combo.currentIndex(), 2)
        self.assertEqual(self.w.big_peak_lbl.text(), "— Hz")
        self.assertEqual(self.w.big_alarm_lbl.text(), "Stopped")
        self.w.start_btn.click()
        self.w.engine._stop_synth_timer()
        self.assertTrue(self.w.engine.is_synth_active())
        self.assertEqual(self.w.engine.synth.preset, "Imbalance (1×)")
        self.w.synth_combo.setCurrentIndex(0)
        self.assertFalse(self.w.start_btn.isChecked())
        self.assertFalse(self.w.engine.is_running)

    def test_mixing_and_rate_changes_preserve_selected_preset(self):
        self.w.device_combo.addItem("Test microphone", 7)
        self.w.device_combo.setCurrentIndex(1)
        with patch.object(d.sd, "query_devices", return_value={"default_samplerate": 48000}), \
                patch.object(d.sd, "InputStream") as stream:
            self.w.synth_combo.setCurrentIndex(2)
            self.assertIs(self.w.engine._stream, stream.return_value)
            self.assertEqual(self.w.engine.synth.preset, "Imbalance (1×)")
            self.assertEqual(self.w.engine.fs, 48000)
            self.assertIn("microphone + Imbalance", self.w.source_status.text())
            self.w.synth_inject_cb.setChecked(False)
            self.assertIsNone(self.w.engine._stream)
            self.w.synth_inject_cb.setChecked(True)
            self.assertIsNotNone(self.w.engine._stream)

    def test_failed_microphone_keeps_synth_fallback(self):
        self.start_synth()
        stream = Mock()
        stream.start.side_effect = RuntimeError("device unavailable")
        with patch.object(d.sd, "query_devices", return_value={"default_samplerate": 44100}), \
                patch.object(d.sd, "InputStream", return_value=stream):
            with self.assertRaisesRegex(RuntimeError, "device unavailable"):
                self.w.engine.start(7)
        self.assertIsNone(self.w.engine._stream)
        self.assertTrue(self.w.engine._synth_timer.isActive())
        stream.close.assert_called_once()

    def test_bandpass_cutoffs_stay_ordered_and_below_nyquist(self):
        self.w.bp_lo_slider.setValue(19999)
        self.assertEqual(self.w.bp_hi_slider.value(), 20000)
        self.w.bp_hi_slider.setValue(21)
        self.assertEqual(self.w.bp_lo_slider.value(), 20)
        self.w.bp_lo_slider.setValue(19999)
        self.w.engine._set_samplerate(8000)
        chain = self.w.engine.chain
        self.assertLess(chain.bp_lo, chain.bp_hi)
        self.assertLess(chain.bp_hi, 4000)
        self.assertEqual(chain.bp_lo, self.w.bp_lo_slider.value())
        self.assertEqual(chain.bp_hi, self.w.bp_hi_slider.value())
        self.w.bp_btn.click()
        self.assertTrue(np.isfinite(chain.process(np.ones(1024))).all())

    def test_recording_completes_from_audio_and_preserves_previous_on_cancel(self):
        self.start_synth()
        self.w.record_btn.click()
        self.assertFalse(self.w.record_btn.isEnabled())
        self.feed(int(np.ceil(d.RECORD_SECONDS * self.w.engine.fs / d.BLOCK_SIZE)))
        clip = self.w.engine.last_record_raw.copy()
        self.assertEqual(len(clip), int(d.RECORD_SECONDS * 44100))
        self.assertIn("Recorded 3.0s", self.w.record_status.text())
        self.assertTrue(self.w.play_raw_btn.isEnabled())
        self.assertFalse(self.w.play_flt_btn.isEnabled())
        self.w.lp_btn.btn.click()
        self.assertTrue(self.w.play_flt_btn.isEnabled())
        self.w.record_btn.click()
        self.feed(2)
        self.w.start_btn.click()
        self.assertIn("cancelled", self.w.record_status.text())
        np.testing.assert_array_equal(self.w.engine.last_record_raw, clip)
        self.w.engine._set_samplerate(48000)
        self.w._after_recording(True)
        self.assertIn("Recorded 3.0s", self.w.record_status.text())

    def test_playback_filters_at_capture_rate_and_does_not_mutate_clip(self):
        t = np.arange(44100) / 44100
        raw = (0.5 * np.sin(2 * np.pi * 1000 * t)
               + 0.3 * np.sin(2 * np.pi * 10000 * t)).astype(np.float32)
        self.w.engine.last_record_raw = raw.copy()
        self.w.engine.last_record_fs = 44100
        self.w.engine._set_samplerate(48000)
        self.w.lp_slider.setValue(2000)
        self.w.lp_btn.btn.click()
        expected_chain = d.FilterChain(44100)
        expected_chain.lp_on = True
        expected_chain.update_cutoffs(lp=2000)
        expected = expected_chain.process_offline(raw)
        expected *= min(0.7 / np.max(np.abs(expected)), 4.0)
        with patch.object(d.PlaybackWorker, "start"):
            self.w._play_back(True)
        actual = self.w._playback_worker.clip
        self.assertEqual(self.w._playback_worker.capture_fs, 44100)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_array_equal(self.w.engine.last_record_raw, raw)

    def test_microphone_recording_preserves_every_sample_across_variable_blocks(self):
        self.start_synth()
        engine = self.w.engine
        engine.start_recording()
        samples = (0.2 * np.sin(2 * np.pi * 440 * np.arange(engine._record_max) / engine.fs)).astype(np.float32)
        offset = 0
        block_sizes = [137, 512, 2048, 731, 4096]
        block = 0
        while offset < len(samples):
            count = min(block_sizes[block % len(block_sizes)], len(samples) - offset)
            incoming = samples[offset:offset + count].copy().reshape(-1, 1)
            engine._callback(incoming, count, None, d.sd.CallbackFlags())
            incoming.fill(0)  # PortAudio reuses callback memory after return.
            offset += count
            block += 1
        self.assertFalse(engine._recording)
        np.testing.assert_array_equal(engine.last_record_raw, samples)
        self.assertEqual(engine.last_record_dropouts, 0)

    def test_capture_gaps_are_reported_in_recording_status(self):
        self.start_synth()
        engine = self.w.engine
        self.w.record_btn.click()
        status = Mock(input_overflow=True, input_underflow=False)
        engine._callback(np.zeros((512, 1), dtype=np.float32), 512, None, status)
        self.feed(int(np.ceil(d.RECORD_SECONDS * engine.fs / d.BLOCK_SIZE)))
        self.assertEqual(engine.last_record_dropouts, 1)
        self.assertIn("audio gap", self.w.record_status.text())

    def test_playback_controls_prevent_restarts_and_recover_after_completion(self):
        self.start_synth()
        self.w.engine.last_record_raw = np.full(10000, 0.1, dtype=np.float32)
        with patch.object(d.PlaybackWorker, "start"):
            self.w._play_back(False)
        worker = self.w._playback_worker
        self.assertFalse(self.w.record_btn.isEnabled())
        self.assertFalse(self.w.play_raw_btn.isEnabled())
        self.assertTrue(self.w.stop_playback_btn.isEnabled())
        self.w._play_back(True)
        self.assertIs(self.w._playback_worker, worker)
        worker.cancelled = True
        self.w._after_playback()
        self.assertTrue(self.w.record_btn.isEnabled())
        self.assertTrue(self.w.play_raw_btn.isEnabled())
        self.assertFalse(self.w.stop_playback_btn.isEnabled())
        self.assertEqual(self.w.record_status.text(), "Playback stopped.")

    def test_fft_full_scale_and_spectrogram_orientation(self):
        self.start_synth()
        k = 128
        tone = np.sin(2 * np.pi * k * np.arange(d.FFT_SIZE) / d.FFT_SIZE).astype(np.float32)
        spectrum = self.w._compute_fft_db(tone)
        self.assertAlmostEqual(spectrum[k], 0.0, places=3)
        self.w.engine._handle_block(tone)
        self.w._tick = 1  # force image redraw
        self.w._update_plots()
        image = self.w.spec_img_item
        self.assertEqual(image.axisOrder, "row-major")
        self.assertEqual(image.image.shape, (self.w.n_bins, d.SPEC_HISTORY))
        self.assertEqual(np.argmax(image.image[:, -1]), k)
        origin = image.mapToParent(QtCore.QPointF(0, 0))
        end = image.mapToParent(QtCore.QPointF(d.SPEC_HISTORY, self.w.n_bins))
        self.assertAlmostEqual(origin.x(), -d.SPEC_SECONDS)
        self.assertAlmostEqual(end.x(), 0)
        self.assertAlmostEqual(end.y(), self.w.engine.fs / 2)
        old_index = self.w._spec_w
        self.w._update_plots()
        self.assertEqual(self.w._spec_w, old_index, "stale audio must not advance history")

    def test_baseline_uses_fresh_frames_and_cancels_on_stop_or_rate_change(self):
        self.start_synth()
        self.w._on_capture_baseline()
        self.w._baseline_timer.stop()
        self.w._baseline_tick()
        self.assertEqual(self.w._baseline_frames, 0)
        self.feed(5)
        self.w._baseline_tick()
        self.assertEqual(self.w._baseline_frames, 1)
        self.w.engine._set_samplerate(48000)
        self.assertFalse(self.w._baseline_capturing)
        self.assertIsNone(self.w.baseline_db)
        self.feed(5)
        self.w._on_capture_baseline()
        self.w.start_btn.click()
        self.assertFalse(self.w._baseline_capturing)
        self.assertFalse(self.w.baseline_btn.isEnabled())

    def test_baseline_boundary_and_alarm_agree(self):
        self.start_synth()
        self.w._on_capture_baseline()
        self.w._baseline_timer.stop()
        for _ in range(20):
            self.feed(5)
            self.w._baseline_tick()
        self.w._baseline_end_ms = 0
        self.feed(5)
        self.w._baseline_tick()
        self.assertIsNotNone(self.w.baseline_db)
        means = self.w._baseline_feat_means
        stds = self.w._baseline_feat_stds
        radius = self.w._baseline_radius_norm
        outside = means + np.array([2.5 * radius, 0]) * stds
        with patch.object(self.w, "_features_from_db", return_value=tuple(outside)):
            self.w._update_ml(self.w.baseline_db)
            self.assertAlmostEqual(self.w.anomaly_score, 2.5)
            self.assertIn("ANOMALY", self.w.big_alarm_lbl.text())
            self.w.thresh_spin.setValue(3)
            self.assertEqual(self.w.big_alarm_lbl.text(), "OK")
        xs, ys = self.w.feat_circle.getData()
        distances = np.hypot((xs - means[0]) / stds[0], (ys - means[1]) / stds[1])
        np.testing.assert_allclose(distances / radius, 3)

    def test_peak_tracks_visible_trace_and_hides_for_silence(self):
        self.start_synth()
        self.w.lp_btn.btn.click()
        self.w.show_flt_cb.setChecked(False)
        self.feed(5)
        self.assertIn("Original peak", self.w.peak_text.toPlainText())
        self.w.show_flt_cb.setChecked(True)
        self.w._update_plots()
        self.assertIn("Filtered peak", self.w.peak_text.toPlainText())
        self.w.engine.reset_buffers()
        self.w.engine._handle_block(np.zeros(d.FFT_SIZE, dtype=np.float32))
        self.w._update_plots()
        self.assertFalse(self.w.peak_marker.isVisible())
        self.assertEqual(self.w.big_peak_lbl.text(), "— Hz")

    def test_belt_squeal_is_independent_of_callback_block_size(self):
        whole = d.SynthSource(44100, 1024)
        chunks = d.SynthSource(44100, 1024)
        whole.set_preset("Belt squeal")
        chunks.set_preset("Belt squeal")
        expected = whole.next_block(4096)
        actual = np.concatenate([chunks.next_block() for _ in range(4)])
        np.testing.assert_allclose(actual, expected, atol=1e-6)


class PlaybackTests(unittest.TestCase):
    def test_output_resampling_preserves_pitch_duration_and_contiguous_samples(self):
        source = (0.3 * np.sin(2 * np.pi * 1000 * np.arange(48000) / 48000)).astype(np.float32)
        worker = d.PlaybackWorker(source, 48000)
        stream = Mock()
        stream.__enter__ = Mock(return_value=stream)
        stream.__exit__ = Mock(return_value=False)
        stream.write.return_value = False
        with patch.object(d.sd, "query_devices", return_value={"default_samplerate": 44100}), \
                patch.object(d.sd, "OutputStream", return_value=stream) as output:
            worker.run()
        self.assertIsNone(worker.error)
        self.assertNotIn("callback", output.call_args.kwargs)
        self.assertEqual(output.call_args.kwargs["latency"], d.AUDIO_BUFFER_SECONDS)
        actual = np.concatenate([call.args[0] for call in stream.write.call_args_list])
        self.assertEqual(len(actual), 44100)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, d.resample_poly(source, 147, 160), atol=1e-6)
        self.assertEqual(np.argmax(np.abs(np.fft.rfft(actual))), 1000)
        self.assertEqual(worker.underflows, 0)
        stream.__exit__.assert_called_once()

    def test_stop_aborts_buffered_audio_and_closes_stream(self):
        worker = d.PlaybackWorker(np.ones(48000, dtype=np.float32), 48000)
        stream = Mock()
        stream.__enter__ = Mock(return_value=stream)
        stream.__exit__ = Mock(return_value=False)
        stream.write.return_value = False
        with patch.object(d.sd, "query_devices", return_value={"default_samplerate": 48000}), \
                patch.object(d.sd, "OutputStream", return_value=stream), \
                patch.object(worker, "isInterruptionRequested", side_effect=[False, False, True]):
            worker.run()
        self.assertTrue(worker.cancelled)
        self.assertEqual(stream.write.call_count, 1)
        stream.abort.assert_called_once()
        stream.__exit__.assert_called_once()

    def test_output_errors_and_underruns_are_retained_for_the_ui(self):
        worker = d.PlaybackWorker(np.zeros(1000, dtype=np.float32), 48000)
        with patch.object(d.sd, "query_devices", side_effect=RuntimeError("No output device")):
            worker.run()
        self.assertEqual(worker.error, "No output device")
        worker = d.PlaybackWorker(np.zeros(1000, dtype=np.float32), 48000)
        stream = Mock()
        stream.__enter__ = Mock(return_value=stream)
        stream.__exit__ = Mock(return_value=False)
        stream.write.return_value = True
        with patch.object(d.sd, "query_devices", return_value={"default_samplerate": 48000}), \
                patch.object(d.sd, "OutputStream", return_value=stream):
            worker.run()
        self.assertEqual(worker.underflows, 1)


@unittest.skipUnless(sys.platform == "darwin", "macOS file visibility flags")
class MacStartupTests(unittest.TestCase):
    def test_hidden_qt_plugin_becomes_discoverable_without_changing_other_files(self):
        with tempfile.TemporaryDirectory() as root:
            platforms = Path(root) / "platforms"
            platforms.mkdir()
            plugin = platforms / "libqcocoa.dylib"
            plugin.touch()
            unrelated = platforms / "notes.txt"
            unrelated.touch()
            for path in (plugin, unrelated):
                os.chflags(path, stat.UF_HIDDEN | stat.UF_NODUMP)
            directory = QtCore.QDir(str(platforms))
            self.assertNotIn(plugin.name, directory.entryList(QtCore.QDir.Files))
            with patch.object(d.QtCore.QLibraryInfo, "location", return_value=root):
                d.prepare_qt_plugins()
            directory.refresh()
            self.assertIn(plugin.name, directory.entryList(QtCore.QDir.Files))
            self.assertEqual(os.stat(plugin).st_flags, stat.UF_NODUMP)
            self.assertTrue(os.stat(unrelated).st_flags & stat.UF_HIDDEN)


if __name__ == "__main__":
    unittest.main()
