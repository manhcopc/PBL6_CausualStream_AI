"""Consumer EMIT và TTS Windows local; nhật ký tránh tự phát lại sau lỗi."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import time

SPEECH_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $voice = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name.StartsWith('en-') } | Select-Object -First 1
    if ($null -eq $voice) { throw 'No English speech voice installed' }
    $synth.SelectVoice($voice.VoiceInfo.Name)
    if ($request.wave_path) { $synth.SetOutputToWaveFile($request.wave_path) }
    else { $synth.SetOutputToDefaultAudioDevice() }
    $synth.Speak([string]$request.text)
} finally { $synth.Dispose() }
'''


def speak_windows(text, wave_path=None):
    if not isinstance(text,str) or not text.strip() or len(text)>500:
        raise ValueError('Invalid speech text')
    if wave_path is not None and Path(wave_path).exists():
        raise FileExistsError(wave_path)
    encoded=base64.b64encode(SPEECH_SCRIPT.encode('utf-16-le')).decode('ascii')
    subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',encoded],
        input=json.dumps(dict(text=text,wave_path=str(Path(wave_path).resolve()) if wave_path else None)),
        text=True,encoding='utf-8',capture_output=True,check=True,timeout=90,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


class CaptionConsumer:
    def __init__(self,session_id,receipt_path,speak=speak_windows):
        if not isinstance(session_id,str) or not session_id:
            raise ValueError('Session ID required')
        self.session_id=session_id
        self.path=Path(receipt_path)
        self.speak=speak
        self.seen=set()
        if self.path.exists():
            for line in self.path.read_text(encoding='utf-8').splitlines():
                row=json.loads(line)
                if row['session_id']==session_id:
                    self.seen.add(row['event_id'])
        self.path.parent.mkdir(parents=True,exist_ok=True)

    def _record(self,event_id,status):
        with self.path.open('a',encoding='utf-8') as handle:
            handle.write(json.dumps(dict(session_id=self.session_id,event_id=event_id,status=status))+'\n')
            handle.flush()
            os.fsync(handle.fileno())

    def deliver(self,event):
        if event.get('action')=='WAIT': return False
        if event.get('action')!='EMIT': raise ValueError('Invalid action')
        event_id,caption=event.get('target_event_id'),event.get('current_caption')
        if not isinstance(event_id,str) or not event_id or not isinstance(caption,str) or not caption.strip() or len(caption)>500:
            raise ValueError('Invalid EMIT payload')
        if event_id in self.seen: return False
        self._record(event_id,'attempted')
        self.seen.add(event_id)
        try:
            self.speak(caption)
        except Exception:
            self._record(event_id,'failed')
            raise
        self._record(event_id,'completed')
        return True


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-dir',required=True,type=Path)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args(argv)
    metadata=json.loads((args.session_dir/'telemetry.jsonl').read_text(encoding='utf-8').splitlines()[0])
    consumer=CaptionConsumer(metadata['session_id'],args.session_dir/'tts-delivery.jsonl')
    path=args.session_dir/'output.jsonl'
    offset=0
    try:
        while True:
            if path.exists():
                with path.open('rb') as handle:
                    handle.seek(offset)
                    while True:
                        line=handle.readline()
                        if not line or not line.endswith(b'\n'): break
                        event=json.loads(line)
                        if consumer.deliver(event):
                            print(event['current_caption'],flush=True)
                        offset=handle.tell()
            if args.once: break
            time.sleep(.2)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__=='__main__':
    raise SystemExit(main())
