import { useState, useEffect, useRef, useCallback } from 'react'
import { HandLandmarker, FilesetResolver, DrawingUtils } from '@mediapipe/tasks-vision'
import kNear from './knear.js'
import './App.css'

// Stoplicht kleuren en gebaren
const TRAFFIC_LIGHTS = {
  stop: { color: 'red', label: 'STOP', icon: '✋', instruction: 'Stoppen!' },
  hurry: { color: 'orange', label: 'HAASTEN', icon: '✌️', instruction: 'Gas geven!' },
  go: { color: 'green', label: 'RIJDEN', icon: '👍', instruction: 'Doorrijden!' }
}

// K waarde voor KNN
const DEFAULT_K = 3

// Minimum samples per gebaar
const MIN_SAMPLES = 20

// Train/test split ratio
const TRAIN_RATIO = 0.8

function App({ onGoToSimulator }) {
  // ==================== STATE ====================
  const [isModelLoaded, setIsModelLoaded] = useState(false)
  const [isWebcamRunning, setIsWebcamRunning] = useState(false)
  const [handData, setHandData] = useState([])
  const [mode, setMode] = useState('training') // training, testing, live

  // KNN state
  const [trainingData, setTrainingData] = useState([])
  const [currentGesture, setCurrentGesture] = useState('stop')
  const [kValue, setKValue] = useState(DEFAULT_K)

  // Stoplicht state
  const [activeLight, setActiveLight] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [currentSpeed, setCurrentSpeed] = useState(0)

  // Accuracy testing state
  const [testResults, setTestResults] = useState(null)
  const [confusionMatrix, setConfusionMatrix] = useState(null)
  const [isTesting, setIsTesting] = useState(false)

  // Steering wheel state
  const [steeringAngle, setSteeringAngle] = useState(0)
  const [isDragging, setIsDragging] = useState(false)

  // Hints state
  const [showHints, setShowHints] = useState(false)

  // ==================== REFS ====================
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const handLandmarkerRef = useRef(null)
  const drawingUtilsRef = useRef(null)
  const animationFrameRef = useRef(null)
  const lastVideoTimeRef = useRef(-1)
  const knnRef = useRef(null)
  const steeringWheelRef = useRef(null)
  const wheelOuterRef = useRef(null)
  const progressRefsMap = useRef({})
  const lastMouseAngleRef = useRef(0)

  // ==================== HELPERS ====================
  
  const flattenLandmarks = (landmarks) => {
    const flattened = []
    for (const landmark of landmarks) {
      flattened.push(landmark.x, landmark.y, landmark.z)
    }
    return flattened
  }

  const getLabelCounts = () => {
    const counts = { stop: 0, hurry: 0, go: 0 }
    for (const item of trainingData) {
      if (counts[item.label] !== undefined) {
        counts[item.label]++
      }
    }
    return counts
  }

  const rebuildKNN = useCallback((data, k = kValue) => {
    const newKnn = new kNear(k)
    for (const item of data) {
      newKnn.learn(item.pose, item.label)
    }
    knnRef.current = newKnn
  }, [kValue])

  // ==================== MEDIAPIPE INIT ====================
  
  useEffect(() => {
    async function initializeHandLandmarker() {
      try {
        console.log("🚀 HandLandmarker initialiseren...")
        
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
        )

        const handLandmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numHands: 1
        })

        handLandmarkerRef.current = handLandmarker
        knnRef.current = new kNear(DEFAULT_K)
        setIsModelLoaded(true)
        console.log("✅ HandLandmarker geladen!")
        
      } catch (error) {
        console.error("❌ Fout:", error)
      }
    }

    initializeHandLandmarker()

    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current)
      }
    }
  }, [])

  // ==================== HAND DETECTION ====================

  const detectHands = useCallback(() => {
    if (!isWebcamRunning || !handLandmarkerRef.current || !videoRef.current || !canvasRef.current) {
      return
    }

    const video = videoRef.current
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')

    if (video.currentTime !== lastVideoTimeRef.current && video.readyState >= 2) {
      lastVideoTimeRef.current = video.currentTime
      
      const startTimeMs = performance.now()
      const results = handLandmarkerRef.current.detectForVideo(video, startTimeMs)

      ctx.clearRect(0, 0, canvas.width, canvas.height)

      if (results.landmarks && results.landmarks.length > 0) {
        const landmarks = results.landmarks[0]

        // Teken hand
        drawingUtilsRef.current.drawConnectors(
          landmarks,
          HandLandmarker.HAND_CONNECTIONS,
          { color: "#ffffff", lineWidth: 2 }
        )
        drawingUtilsRef.current.drawLandmarks(
          landmarks,
          { color: "#fbbf24", fillColor: "#fbbf24", lineWidth: 1, radius: 3 }
        )

        setHandData([landmarks])

        // Live mode: voorspel en update stoplicht
        if (mode === 'live' && trainingData.length > 0 && knnRef.current) {
          const flattened = flattenLandmarks(landmarks)
          const result = knnRef.current.classify(flattened)
          setPrediction(result)
          setActiveLight(result)
        }
      } else {
        setHandData([])
        if (mode === 'live') {
          setPrediction(null)
          // Houd laatste licht actief of zet op null
        }
      }
    }

    animationFrameRef.current = requestAnimationFrame(detectHands)
  }, [isWebcamRunning, mode, trainingData.length])

  useEffect(() => {
    if (isWebcamRunning) {
      detectHands()
    }
    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current)
      }
    }
  }, [isWebcamRunning, detectHands])

  // ==================== SPEEDOMETER ANIMATION ====================

  useEffect(() => {
    let targetSpeed = 0
    let speedStep = 2
    
    if (activeLight === 'go') {
      targetSpeed = 80
      speedStep = 3
    } else if (activeLight === 'hurry') {
      targetSpeed = 85
      speedStep = 5 // Sneller accelereren naar 85
    } else if (activeLight === 'stop') {
      targetSpeed = 0
      speedStep = 4 // Afremmen
    }

    const interval = setInterval(() => {
      setCurrentSpeed(prev => {
        if (prev < targetSpeed) {
          return Math.min(prev + speedStep, targetSpeed)
        } else if (prev > targetSpeed) {
          return Math.max(prev - speedStep, targetSpeed)
        }
        return prev
      })
    }, 50)

    return () => clearInterval(interval)
  }, [activeLight])

  // ==================== WEBCAM ====================

  const toggleWebcam = async () => {
    if (isWebcamRunning) {
      const stream = videoRef.current?.srcObject
      if (stream) {
        stream.getTracks().forEach(track => track.stop())
      }
      setIsWebcamRunning(false)
      setHandData([])
      setPrediction(null)
      
      if (canvasRef.current) {
        const ctx = canvasRef.current.getContext('2d')
        ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height)
      }
    } else {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 1280, height: 720, facingMode: "user" }
        })
        
        videoRef.current.srcObject = stream
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play()
          canvasRef.current.width = videoRef.current.videoWidth
          canvasRef.current.height = videoRef.current.videoHeight
          const ctx = canvasRef.current.getContext('2d')
          drawingUtilsRef.current = new DrawingUtils(ctx)
          setIsWebcamRunning(true)
        }
      } catch (error) {
        console.error("❌ Webcam fout:", error)
        alert("Kon webcam niet starten: " + error.message)
      }
    }
  }

  // ==================== STEERING WHEEL ====================

  const getAngleFromCenter = (e, element) => {
    const rect = element.getBoundingClientRect()
    const centerX = rect.left + rect.width / 2
    const centerY = rect.top + rect.height / 2
    const deltaX = e.clientX - centerX
    const deltaY = e.clientY - centerY
    return Math.atan2(deltaY, deltaX) * (180 / Math.PI)
  }

  const handleSteeringMouseDown = (e) => {
    if (!steeringWheelRef.current) return
    setIsDragging(true)
    lastMouseAngleRef.current = getAngleFromCenter(e, steeringWheelRef.current)
  }

  const handleSteeringMouseMove = (e) => {
    if (!isDragging || !steeringWheelRef.current) return
    
    const currentAngle = getAngleFromCenter(e, steeringWheelRef.current)
    const deltaAngle = currentAngle - lastMouseAngleRef.current
    
    // Beperk de rotatie tot -180 tot 180 graden
    setSteeringAngle(prev => {
      let newAngle = prev + deltaAngle
      newAngle = Math.max(-180, Math.min(180, newAngle))
      return newAngle
    })
    
    lastMouseAngleRef.current = currentAngle
  }

  const handleSteeringMouseUp = () => {
    setIsDragging(false)
  }

  // Global mouse up listener voor wanneer muis buiten stuur gaat
  useEffect(() => {
    const handleGlobalMouseUp = () => setIsDragging(false)
    const handleGlobalMouseMove = (e) => {
      if (isDragging && steeringWheelRef.current) {
        handleSteeringMouseMove(e)
      }
    }
    
    window.addEventListener('mouseup', handleGlobalMouseUp)
    window.addEventListener('mousemove', handleGlobalMouseMove)
    
    return () => {
      window.removeEventListener('mouseup', handleGlobalMouseUp)
      window.removeEventListener('mousemove', handleGlobalMouseMove)
    }
  }, [isDragging])

  // Stuur automatisch terug naar beginstand wanneer losgelaten
  useEffect(() => {
    if (isDragging || steeringAngle === 0) return // Stop als aan het slepen of al op 0
    
    const returnInterval = setInterval(() => {
      setSteeringAngle(prev => {
        if (Math.abs(prev) <= 5) {
          return 0 // Snap naar 0 als bijna daar
        }
        // Draai geleidelijk terug naar 0 (proportioneel aan afstand)
        const returnSpeed = Math.max(3, Math.abs(prev) * 0.15)
        if (prev > 0) {
          return prev - returnSpeed
        } else {
          return prev + returnSpeed
        }
      })
    }, 20)

    return () => clearInterval(returnInterval)
  }, [isDragging, steeringAngle])

  // Update stuur rotatie via DOM
  useEffect(() => {
    if (wheelOuterRef.current) {
      wheelOuterRef.current.style.transform = `rotate(${steeringAngle}deg)`
    }
  }, [steeringAngle])

  // ==================== TRAINING ====================

  const saveGesture = () => {
    if (handData.length === 0) {
      alert("Geen hand gedetecteerd!")
      return
    }

    const flattened = flattenLandmarks(handData[0])
    const newSample = { pose: flattened, label: currentGesture }
    
    const newData = [...trainingData, newSample]
    setTrainingData(newData)
    rebuildKNN(newData)
    
    console.log(`✅ ${TRAFFIC_LIGHTS[currentGesture].icon} ${currentGesture} opgeslagen`)
  }

  const clearTrainingData = () => {
    if (confirm("Alle training data verwijderen?")) {
      setTrainingData([])
      knnRef.current = new kNear(kValue)
      setTestResults(null)
      setConfusionMatrix(null)
    }
  }

  const undoLast = () => {
    if (trainingData.length === 0) return
    const newData = trainingData.slice(0, -1)
    setTrainingData(newData)
    rebuildKNN(newData)
  }

  // ==================== ACCURACY TESTING ====================

  const runAccuracyTest = () => {
    if (trainingData.length < 20) {
      alert("Je hebt minstens 20 samples nodig om te testen!")
      return
    }

    setIsTesting(true)

    // Shuffle data
    const shuffled = [...trainingData].sort(() => Math.random() - 0.5)
    
    // Split in train en test
    const splitIndex = Math.floor(shuffled.length * TRAIN_RATIO)
    const trainSet = shuffled.slice(0, splitIndex)
    const testSet = shuffled.slice(splitIndex)

    if (testSet.length === 0) {
      alert("Niet genoeg data voor test set!")
      setIsTesting(false)
      return
    }

    // Train KNN met train set
    const testKnn = new kNear(kValue)
    for (const item of trainSet) {
      testKnn.learn(item.pose, item.label)
    }

    // Test en bereken accuracy
    let correct = 0
    const matrix = {}
    const labels = Object.keys(TRAFFIC_LIGHTS)
    
    // Initialize confusion matrix
    for (const actual of labels) {
      matrix[actual] = {}
      for (const predicted of labels) {
        matrix[actual][predicted] = 0
      }
    }

    // Run tests
    const details = []
    for (const testItem of testSet) {
      const prediction = testKnn.classify(testItem.pose)
      const isCorrect = prediction === testItem.label
      if (isCorrect) correct++
      
      // Update confusion matrix
      if (matrix[testItem.label] && matrix[testItem.label][prediction] !== undefined) {
        matrix[testItem.label][prediction]++
      }

      details.push({
        actual: testItem.label,
        predicted: prediction,
        correct: isCorrect
      })
    }

    const accuracy = (correct / testSet.length) * 100

    setTestResults({
      accuracy: accuracy.toFixed(1),
      correct,
      total: testSet.length,
      trainSize: trainSet.length,
      details
    })
    setConfusionMatrix(matrix)
    setIsTesting(false)

    console.log(`📊 Accuracy: ${accuracy.toFixed(1)}% (${correct}/${testSet.length})`)
  }

  // ==================== K VALUE ====================

  const updateKValue = (newK) => {
    setKValue(newK)
    if (trainingData.length > 0) {
      rebuildKNN(trainingData, newK)
    }
  }

  // ==================== EXPORT/IMPORT ====================

  const exportData = () => {
    if (trainingData.length === 0) {
      alert("Geen data om te exporteren!")
      return
    }
    const shuffled = [...trainingData].sort(() => Math.random() - 0.5)
    const blob = new Blob([JSON.stringify(shuffled, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = 'verkeers-gebaren-data.json'
    link.click()
    URL.revokeObjectURL(url)
  }

  const importData = (event) => {
    const file = event.target.files[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = (e) => {
      try {
        const imported = JSON.parse(e.target.result)
        if (!Array.isArray(imported)) throw new Error("Ongeldige data")
        
        const shuffled = [...imported].sort(() => Math.random() - 0.5)
        setTrainingData(imported)
        rebuildKNN(shuffled)
        
        alert(`${imported.length} samples geïmporteerd!`)
      } catch (error) {
        alert("Fout bij importeren: " + error.message)
      }
    }
    reader.readAsText(file)
    event.target.value = ''
  }

  // ==================== RENDER ====================

  const labelCounts = getLabelCounts()
  const totalSamples = trainingData.length
  const canGoLive = Object.values(labelCounts).every(c => c >= MIN_SAMPLES) && 
                    Object.values(labelCounts).filter(c => c > 0).length >= 2

  return (
    <div className="app traffic-app">
      {/* Header */}
      <header className="header">
        <h1>Theorie Trainer</h1>
        <p>Hulptool voor Rij-instructeurs</p>
        <button 
          className="simulator-nav-btn"
          onClick={onGoToSimulator}
        >
          🚘🕹️ Naar Praktijk
        </button>
      </header>

      <main className="main two-column-layout">
        {/* Linker kolom: Auto */}
        <div className="left-column">
          {/* Auto met voorruit (webcam) en stoplicht */}
          <section className="driving-view">
          {/* De Auto */}
          <div className="car-interior">
            {/* Dashboard */}
            <div className="dashboard">
              <div className="dashboard-left">
                <div className={`speedometer ${currentSpeed > 80 ? 'speeding' : ''}`}>
                  <span className="speed-value">{Math.round(currentSpeed)}</span>
                  <span className="speed-unit">km/h</span>
                </div>
              </div>
              <div className="dashboard-center">
                <span className="car-brand">🚘🕹️ THEORIE TRAINER</span>
              </div>
              <div className="dashboard-right">
                <div className="fuel-indicator">
                  <span>⛽</span>
                </div>
              </div>
            </div>

            {/* Voorruit (webcam) */}
            <div className="windshield">
              <div className="windshield-frame">
                {/* Achteruitkijkspiegel met stoplicht */}
                <div className="rearview-mirror">
                  <div className="mirror-content">
                    <div className="mini-traffic-light">
                      <div className={`mini-light red ${activeLight === 'stop' ? 'active' : ''}`}></div>
                      <div className={`mini-light orange ${activeLight === 'hurry' ? 'active' : ''}`}></div>
                      <div className={`mini-light green ${activeLight === 'go' ? 'active' : ''}`}></div>
                    </div>
                  </div>
                </div>

                {/* Video/Canvas */}
                <video ref={videoRef} autoPlay playsInline />
                <canvas ref={canvasRef} />
                
                {!isWebcamRunning && (
                  <div className="video-placeholder">
                    <span>🚗</span>
                    <p>Start de camera om te rijden</p>
                  </div>
                )}

                {/* Stoplicht in de hoek */}
                <div className="road-traffic-light large">
                  <div className="traffic-light-pole">
                    <div className="traffic-light-box">
                      <div className={`road-light red ${activeLight === 'stop' ? 'active' : ''}`}>
                        <span className="light-gesture">✋</span>
                      </div>
                      <div className={`road-light orange ${activeLight === 'hurry' ? 'active' : ''}`}>
                        <span className="light-gesture">✌️</span>
                      </div>
                      <div className={`road-light green ${activeLight === 'go' ? 'active' : ''}`}>
                        <span className="light-gesture">👍</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Instructie overlay */}
                {mode === 'live' && activeLight && (
                  <div className={`driving-instruction ${activeLight}`}>
                    {TRAFFIC_LIGHTS[activeLight].icon} {TRAFFIC_LIGHTS[activeLight].instruction}
                  </div>
                )}
              </div>
            </div>

            {/* Stuur en Contact */}
            <div className="steering-area">
              {/* Stuur */}
              <div 
                className={`steering-wheel ${isDragging ? 'dragging' : ''}`}
                ref={steeringWheelRef}
                onMouseDown={handleSteeringMouseDown}
              >
                <div 
                  className="wheel-outer"
                  ref={wheelOuterRef}
                >
                  <div className="wheel-inner">
                    <div className="wheel-logo">
                      <img src="/ferrari-logo.png" alt="Ferrari" />
                    </div>
                  </div>
                  <div className="wheel-spoke left"></div>
                  <div className="wheel-spoke right"></div>
                  <div className="wheel-spoke bottom"></div>
                </div>
              </div>

              {/* Contactslot met sleutel */}
              <div 
                className={`ignition ${isWebcamRunning ? 'started' : ''} ${!isModelLoaded ? 'disabled' : ''}`}
                onClick={() => isModelLoaded && toggleWebcam()}
                title={!isModelLoaded ? 'Laden...' : isWebcamRunning ? 'Klik om te stoppen' : 'Klik om te starten'}
              >
                <div className="ignition-slot">
                  <div className="slot-inner"></div>
                </div>
                <div className={`car-key ${isWebcamRunning ? 'turned' : ''}`}>
                  <div className="key-head">
                    <span className="key-icon">🔑</span>
                  </div>
                  <div className="key-shaft"></div>
                </div>
                <span className="ignition-status">
                  {isWebcamRunning ? 'ON' : 'OFF'}
                </span>
              </div>
            </div>
          </div>
        </section>

        {/* Hints Knop - onder de auto */}
        <div className="hints-section">
          <button 
            className={`hints-toggle ${showHints ? 'open' : ''}`}
            onClick={() => setShowHints(!showHints)}
          >
            <span className="hints-icon">💡</span>
            <span>Hoe train ik het model?</span>
            <span className={`hints-arrow ${showHints ? 'open' : ''}`}>▼</span>
          </button>
          
          {showHints && (
            <div className="hints-content">
              <h3>🎓 Training Handleiding</h3>
              
              <div className="hint-step">
                <div className="step-number">1</div>
                <div className="step-content">
                  <h4>Start de Camera</h4>
                  <p>Klik op de sleutel rechts van het stuur om de webcam te starten.</p>
                </div>
              </div>

              <div className="hint-step">
                <div className="step-number">2</div>
                <div className="step-content">
                  <h4>Kies een Gebaar</h4>
                  <p>Selecteer rechts welk gebaar je wilt trainen:</p>
                  <ul>
                    <li><strong>✋ STOP:</strong> Open hand, palm naar camera</li>
                    <li><strong>✌️ HAASTEN:</strong> Peace teken (2 vingers)</li>
                    <li><strong>👍 RIJDEN:</strong> Duim omhoog</li>
                  </ul>
                </div>
              </div>

              <div className="hint-step">
                <div className="step-number">3</div>
                <div className="step-content">
                  <h4>Opslaan (min. 10x per gebaar)</h4>
                  <p>Maak het gebaar voor de camera en klik "Opslaan". Varieer je positie voor betere herkenning!</p>
                </div>
              </div>

              <div className="hint-step">
                <div className="step-number">4</div>
                <div className="step-content">
                  <h4>Testen & Live</h4>
                  <p>Test je accuracy (streef naar 80%+), dan kun je naar Live modus!</p>
                </div>
              </div>
            </div>
          )}
        </div>
        </div>

        {/* Rechter kolom: Panels */}
        <div className="right-column">
        {/* Mode Tabs */}
        <section className="mode-tabs">
          <button 
            className={`tab ${mode === 'training' ? 'active' : ''}`}
            onClick={() => setMode('training')}
          >
            📝 Trainen
          </button>
          <button 
            className={`tab ${mode === 'testing' ? 'active' : ''}`}
            onClick={() => setMode('testing')}
            disabled={totalSamples < 10}
          >
            📊 Testen
          </button>
          <button 
            className={`tab ${mode === 'live' ? 'active' : ''}`}
            onClick={() => setMode('live')}
            disabled={!canGoLive}
          >
            🚦 Live
          </button>
        </section>

        {/* Training Panel */}
        {mode === 'training' && (
          <section className="panel training-panel">
            <h2>📝 Gebaren Trainen</h2>
            
            <div className="gesture-selector">
              <p>Kies een gebaar om te trainen:</p>
              <div className="gesture-buttons">
                {Object.entries(TRAFFIC_LIGHTS).map(([key, value]) => (
                  <button
                    key={key}
                    className={`gesture-btn ${key} ${currentGesture === key ? 'selected' : ''}`}
                    onClick={() => setCurrentGesture(key)}
                  >
                    <span className="gesture-icon">{value.icon}</span>
                    <span className="gesture-label">{value.label}</span>
                    <span className="gesture-count">{labelCounts[key]}x</span>
                  </button>
                ))}
              </div>
            </div>

            <div className="training-actions">
              <button 
                className="btn save-btn"
                onClick={saveGesture}
                disabled={!isWebcamRunning || handData.length === 0}
              >
                💾 Opslaan ({TRAFFIC_LIGHTS[currentGesture].icon})
              </button>
              <button className="btn secondary" onClick={undoLast} disabled={totalSamples === 0}>
                ↩️ Undo
              </button>
            </div>

            {/* Progress */}
            <div className="training-progress">
              <h3>Voortgang ({totalSamples} totaal)</h3>
              {Object.entries(TRAFFIC_LIGHTS).map(([key, value]) => {
                const count = labelCounts[key]
                const progress = Math.min((count / MIN_SAMPLES) * 100, 100)
                const isComplete = count >= MIN_SAMPLES
                return (
                  <div key={key} className="progress-item">
                    <span className="progress-label">
                      {value.icon} {value.label}
                    </span>
                    <div className="progress-bar">
                      <div 
                        className={`progress-fill ${key} ${isComplete ? 'complete' : ''}`}
                        ref={(el) => {
                          if (el) {
                            progressRefsMap.current[key] = el
                            el.style.width = `${progress}%`
                          }
                        }}
                      />
                    </div>
                    <span className={`progress-count ${isComplete ? 'complete' : ''}`}>
                      {count}/{MIN_SAMPLES}
                    </span>
                  </div>
                )
              })}
            </div>

            {/* Data Actions */}
            <div className="data-actions">
              <button className="btn secondary" onClick={exportData} disabled={totalSamples === 0}>
                📥 Export
              </button>
              <label className="btn secondary">
                📤 Import
                <input type="file" accept=".json" onChange={importData} hidden />
              </label>
              <button className="btn danger" onClick={clearTrainingData} disabled={totalSamples === 0}>
                🗑️ Wissen
              </button>
            </div>

            {/* Tips */}
            <div className="tips">
              <h4>💡 Tips:</h4>
              <ul>
                <li><strong>✋ STOP:</strong> Open hand, palm naar camera</li>
                <li><strong>✌️ HAASTEN:</strong> Peace teken (2 vingers)</li>
                <li><strong>👍 RIJDEN:</strong> Duim omhoog</li>
                <li>Verzamel minstens {MIN_SAMPLES} samples per gebaar</li>
                <li>Varieer je handpositie voor betere herkenning</li>
              </ul>
            </div>
          </section>
        )}

        {/* Testing Panel */}
        {mode === 'testing' && (
          <section className="panel testing-panel">
            <h2>📊 Accuracy Testen</h2>

            {/* K Value Setting */}
            <div className="k-setting">
              <label>K-waarde (aantal buren):</label>
              <div className="k-buttons">
                {[1, 3, 5, 7, 9].map(k => (
                  <button
                    key={k}
                    className={`k-btn ${kValue === k ? 'active' : ''}`}
                    onClick={() => updateKValue(k)}
                  >
                    {k}
                  </button>
                ))}
              </div>
      </div>

            <button 
              className="btn test-btn"
              onClick={runAccuracyTest}
              disabled={isTesting || totalSamples < 10}
            >
              {isTesting ? '⏳ Testen...' : '🧪 Test Accuracy'}
        </button>

            <p className="test-info">
              Test gebruikt {Math.round((1 - TRAIN_RATIO) * 100)}% van je data ({Math.floor(totalSamples * (1 - TRAIN_RATIO))} samples)
            </p>

            {/* Results */}
            {testResults && (
              <div className="test-results">
                <div className={`accuracy-display ${testResults.accuracy >= 80 ? 'good' : testResults.accuracy >= 60 ? 'medium' : 'poor'}`}>
                  <span className="accuracy-value">{testResults.accuracy}%</span>
                  <span className="accuracy-label">Accuracy</span>
                  <span className="accuracy-detail">{testResults.correct}/{testResults.total} correct</span>
                </div>

                {/* Confusion Matrix */}
                {confusionMatrix && (
                  <div className="confusion-matrix">
                    <h3>Confusion Matrix</h3>
                    <table>
                      <thead>
                        <tr>
                          <th>Real ↓ Predict →</th>
                          {Object.keys(TRAFFIC_LIGHTS).map(key => (
                            <th key={key}>{TRAFFIC_LIGHTS[key].icon}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {Object.keys(TRAFFIC_LIGHTS).map(actual => (
                          <tr key={actual}>
                            <td className="row-label">{TRAFFIC_LIGHTS[actual].icon} {TRAFFIC_LIGHTS[actual].label}</td>
                            {Object.keys(TRAFFIC_LIGHTS).map(predicted => {
                              const value = confusionMatrix[actual]?.[predicted] || 0
                              const isCorrect = actual === predicted
                              return (
                                <td 
                                  key={predicted} 
                                  className={`matrix-cell ${isCorrect ? 'correct' : value > 0 ? 'incorrect' : ''}`}
                                >
                                  {value}
                                </td>
                              )
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="matrix-hint">
                      ✅ Diagonaal = correct | ❌ Rest = fouten
                    </p>
                  </div>
                )}
              </div>
            )}
          </section>
        )}

        {/* Live Panel */}
        {mode === 'live' && (
          <section className="panel live-panel">
            <h2>🚦 Live Modus</h2>
            
            <div className="live-status">
              {!isWebcamRunning ? (
                <p className="status-message">Start de camera om te beginnen</p>
              ) : handData.length === 0 ? (
                <p className="status-message">Houd je hand voor de camera...</p>
              ) : prediction ? (
                <div className={`live-prediction ${prediction}`}>
                  <span className="prediction-icon">{TRAFFIC_LIGHTS[prediction]?.icon}</span>
                  <span className="prediction-text">{TRAFFIC_LIGHTS[prediction]?.label}</span>
                </div>
              ) : (
                <p className="status-message">Herkenning...</p>
              )}
            </div>

            <div className="live-legend">
              <h3>Gebaren:</h3>
              <div className="legend-items">
                {Object.entries(TRAFFIC_LIGHTS).map(([key, value]) => (
                  <div key={key} className={`legend-item ${key}`}>
                    <span className="legend-icon">{value.icon}</span>
                    <span className="legend-label">{value.label}</span>
                    <span className="legend-instruction">{value.instruction}</span>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}
        </div>
      </main>

      <footer className="footer">
        <p>PRG8 - Theorie Trainer met MediaPipe & KNN</p>
      </footer>

      {/* Rijdend autootje onderaan */}
      <div className="driving-car-container">
        <div className="driving-car">
          <div className="dc-top1">
            <div className="dc-window1"></div>
            <div className="dc-window2"></div>
          </div>
          <div className="dc-top2">
            <div className="dc-door">
              <div className="dc-door-knob"></div>
            </div>
          </div>
          <div className="dc-bottom">
            <div className="dc-wheel1-top"></div>
            <div className="dc-wheel1">
              <div className="dc-wheel-dot1"></div>
              <div className="dc-wheel-dot2"></div>
              <div className="dc-wheel-dot3"></div>
              <div className="dc-wheel-dot4"></div>
            </div>
            <div className="dc-wheel2-top"></div>
            <div className="dc-wheel2">
              <div className="dc-wheel-dot1"></div>
              <div className="dc-wheel-dot2"></div>
              <div className="dc-wheel-dot3"></div>
              <div className="dc-wheel-dot4"></div>
            </div>
          </div>
          <div className="dc-headlight"></div>
          <div className="dc-headlight-beam"></div>
        </div>
      </div>
    </div>
  )
}

export default App
