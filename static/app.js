// Utilities
function switchTab(tabId) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
    document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
    document.getElementById(tabId).classList.add('active');
    event.currentTarget.classList.add('active');
}

function updateVerdict(elId, val, conf) {
    const el = document.getElementById(elId);
    el.className = "verdict-box " + val;
    el.innerText = `${val} [${conf}%]`;
}

function updatePill(id, isDanger, text) {
    const el = document.getElementById(id);
    if(isDanger) {
        el.className = "pill danger";
        el.querySelector('.val').innerText = text || "DETECTED";
    } else {
        el.className = "pill safe";
        el.querySelector('.val').innerText = text || "OK";
    }
}

// ─── MODULE 1: Live Face Detect ──────────────────────────────────────────
let webcamStream = null;
let webcamInterval = null;

async function startWebcam() {
    const video = document.getElementById('webcamVideo');
    document.getElementById('faceLiveBadge').style.display = 'block';
    document.getElementById('startCamBtn').disabled = true;
    document.getElementById('stopCamBtn').disabled = false;
    
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = webcamStream;
        
        // Start capture loop
        webcamInterval = setInterval(captureAndSendFrame, 500);
    } catch (e) {
        alert("Camera access denied or unavailable.");
        stopWebcam();
    }
}

function stopWebcam() {
    if(webcamInterval) clearInterval(webcamInterval);
    if(webcamStream) webcamStream.getTracks().forEach(t => t.stop());
    document.getElementById('webcamVideo').srcObject = null;
    document.getElementById('faceLiveBadge').style.display = 'none';
    document.getElementById('startCamBtn').disabled = false;
    document.getElementById('stopCamBtn').disabled = true;
    document.getElementById('faceOverlay').style.borderColor = 'transparent';
}

function captureAndSendFrame() {
    const video = document.getElementById('webcamVideo');
    if(!video.videoWidth) return;
    
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth / 2;
    canvas.height = video.videoHeight / 2;
    canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
    
    const b64 = canvas.toDataURL('image/jpeg', 0.8);
    
    fetch('/live-face-detect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: b64 })
    }).then(r => r.json()).then(res => {
        if(res.label && res.label !== "UNKNOWN") {
            const isFake = res.label === "FAKE";
            
            document.getElementById('faceOverlay').style.borderColor = isFake ? 'var(--red)' : 'var(--green)';
            document.getElementById('faceVerdict').innerText = res.label;
            document.getElementById('faceVerdict').className = "verdict-box " + res.label;
            document.getElementById('faceConf').innerText = res.confidence + "%";
            
            updatePill('fb_blend', res.flags.facial_boundary_blending);
            updatePill('fb_eye', res.flags.eye_blink_inconsistency);
            updatePill('fb_skin', res.flags.skin_texture_artifacts);
        }
    }).catch(console.error);
}

// ─── MODULE 2: Live Voice Detect ─────────────────────────────────────────
let micStream = null;
let mediaRecorder = null;
let audioChunks = [];
let audioContext, analyser, dataArray;
let drawVisual;

// Speech Recognition for Live Transcript (Web Speech API)
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onresult = (event) => {
        let text = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
            text += event.results[i][0].transcript;
        }
        document.getElementById('liveTranscript').innerText = text;
    };
}

async function startMic() {
    document.getElementById('voiceLiveBadge').style.display = 'block';
    document.getElementById('startMicBtn').disabled = true;
    document.getElementById('stopMicBtn').disabled = false;
    
    if(recognition) recognition.start();

    try {
        micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        
        // Setup Visualizer
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioContext.createAnalyser();
        const src = audioContext.createMediaStreamSource(micStream);
        src.connect(analyser);
        analyser.fftSize = 256;
        const bufferLength = analyser.frequencyBinCount;
        dataArray = new Uint8Array(bufferLength);
        visualizeMic();
        
        // Setup Media Recorder for chunking
        mediaRecorder = new MediaRecorder(micStream);
        mediaRecorder.ondataavailable = e => { if (e.data.size > 0) audioChunks.push(e.data); };
        
        mediaRecorder.onstop = () => {
            const blob = new Blob(audioChunks, { type: 'audio/webm' });
            sendAudioChunk(blob);
            audioChunks = [];
            // If still recording, immediately start again to capture next chunk
            if(document.getElementById('stopMicBtn').disabled === false) {
                mediaRecorder.start();
                setTimeout(() => { if(mediaRecorder.state === 'recording') mediaRecorder.stop(); }, 3000);
            }
        };
        
        mediaRecorder.start();
        setTimeout(() => { if(mediaRecorder.state === 'recording') mediaRecorder.stop(); }, 3000); // 3 sec chunks
        
    } catch (e) {
        alert("Mic access denied");
        stopMic();
    }
}

function stopMic() {
    if(micStream) micStream.getTracks().forEach(t => t.stop());
    if(audioContext) audioContext.close();
    cancelAnimationFrame(drawVisual);
    if(recognition) recognition.stop();
    
    document.getElementById('voiceLiveBadge').style.display = 'none';
    document.getElementById('startMicBtn').disabled = false;
    document.getElementById('stopMicBtn').disabled = true;
    document.getElementById('liveTranscript').innerText = "...";
    
    // Clear canvas
    const canvas = document.getElementById('voiceCanvas');
    canvas.getContext('2d').clearRect(0,0, canvas.width, canvas.height);
}

function visualizeMic() {
    const canvas = document.getElementById('voiceCanvas');
    const ct = canvas.getContext('2d');
    
    function draw() {
        drawVisual = requestAnimationFrame(draw);
        analyser.getByteFrequencyData(dataArray);
        ct.fillStyle = 'rgb(10, 10, 15)';
        ct.fillRect(0, 0, canvas.width, canvas.height);
        
        const barWidth = (canvas.width / analyser.frequencyBinCount) * 2.5;
        let x = 0;
        
        for(let i = 0; i < analyser.frequencyBinCount; i++) {
            const barHeight = dataArray[i] / 2;
            ct.fillStyle = `rgb(${barHeight + 100}, 255, 255)`; // Cyan range
            ct.fillRect(x, canvas.height - barHeight, barWidth, barHeight);
            x += barWidth + 1;
        }
    }
    draw();
}

function sendAudioChunk(blob) {
    const fd = new FormData();
    fd.append('audio', blob, 'chunk.webm');
    
    fetch('/live-voice-detect', {
        method: 'POST', body: fd
    }).then(r => r.json()).then(res => {
        if(res.label) {
            updateVerdict('voiceVerdict', res.label.includes("SYNTHESIZED") ? "FAKE" : "REAL", res.confidence);
            document.getElementById('voiceConf').innerText = res.confidence + "%";
            
            updatePill('vb_pros', res.flags.unnatural_prosody);
            updatePill('vb_pitch', res.flags.pitch_discontinuity);
            updatePill('vb_breath', res.flags.breath_pattern_missing);
            updatePill('vb_noise', res.flags.background_signature_anomaly);
        }
    }).catch(console.error);
}

// ─── FILE UPLOAD HANDLERS ────────────────────────────────────────────────

function processFile(inputId, endpoint, callback) {
    const input = document.getElementById(inputId);
    if(!input.files.length) return;
    
    const file = input.files[0];
    const fd = new FormData();
    fd.append("file", file);
    
    fetch(endpoint, { method: "POST", body: fd })
        .then(r => r.json())
        .then(res => callback(res, file))
        .catch(err => alert("Processing Error: " + err));
}

// ─── MODULE 3: Call Analysis ─────────────────────────────────────────────
let callChartInstance = null;
function renderCallResults(res) {
    if(res.error) return alert(res.error);
    
    document.getElementById('callResCard').style.display = 'block';
    updateVerdict('callVerdict', res.verdict, res.confidence);
    document.getElementById('callSpeakers').innerText = res.speaker_count;
    document.getElementById('callDuration').innerText = res.duration + "s";
    
    const anomBox = document.getElementById('callAnomalies');
    anomBox.innerHTML = res.anomalies.map(a => `[${a.time}] ${a.detail}`).join('<br>') || "NO ANOMALIES DETECTED.";
    
    // Render Chart.js
    const ctx = document.getElementById('callChart').getContext('2d');
    if(callChartInstance) callChartInstance.destroy();
    
    callChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: res.timeline_labels,
            datasets: [{
                label: 'Authenticity Confidence',
                data: res.timeline_data,
                borderColor: '#00ffff',
                backgroundColor: 'rgba(0, 255, 255, 0.1)',
                tension: 0.3, fill: true
            }]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            scales: { y: { min: 0, max: 100 } },
            plugins: { legend: { display: false } }
        }
    });
}

// ─── MODULE 4: Interview Analysis ────────────────────────────────────────
function renderIntResults(res) {
    if(res.error) return alert(res.error);
    
    document.getElementById('intResCard').style.display = 'block';
    updateVerdict('intVerdict', res.verdict, res.confidence);
    
    document.getElementById('intIdentity').innerText = res.identity_score + "%";
    document.getElementById('intLip').innerText = res.lip_sync_score + "%";
    
    updatePill('intVPill', res.flags.virtual_bg_detected);
    updatePill('intEPill', res.flags.eye_gaze_deviation);
    updatePill('intVoicePill', res.flags.voice_mismatch);
    updatePill('intSwapPill', res.flags.face_swap_artifacts);
}

// ─── MODULE 5: Enhanced File Scan ────────────────────────────────────────
function renderEnhResults(res) {
    if(res.error) return alert(res.error);
    
    document.getElementById('enhResCard').style.display = 'block';
    updateVerdict('enhVerdict', res.verdict, res.confidence);
    
    document.getElementById('enhConf').innerText = res.confidence + "%";
    document.getElementById('enhVidScore').innerText = res.video_score + "%";
    document.getElementById('enhAudScore').innerText = res.audio_score + "%";
    document.getElementById('enhFrames').innerText = res.frame_count;
}

// ─── DEMO HANDLERS ───────────────────────────────────────────────────────
function loadDemo(tab) {
    switchTab(tab);
    if(tab === 'mod3') {
        renderCallResults({
            verdict: "SUSPICIOUS", confidence: 72, duration: 120, timeline_labels: ["0s", "30s", "60s", "90s"],
            timeline_data: [90, 88, 45, 60], speaker_count: 2, anomalies: [{time: "01:00", detail: "Background drop - Deepfake voice cloning splice"}]
        });
    } else if(tab === 'mod4') {
        renderIntResults({
            verdict: "LIKELY IMPERSONATION", confidence: 94, identity_score: 55, lip_sync_score: 41,
            flags: {virtual_bg_detected: true, eye_gaze_deviation: true, voice_mismatch: true, face_swap_artifacts: true}
        });
    } else if(tab === 'mod5') {
        renderEnhResults({
            verdict: "REAL", confidence: 99.1, video_score: 99.1, audio_score: 98.7, frame_count: 30
        });
    }
}
