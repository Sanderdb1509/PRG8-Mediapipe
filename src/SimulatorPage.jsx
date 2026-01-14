import { useState, useEffect, useRef, useCallback } from 'react'
import { HandLandmarker, FilesetResolver, DrawingUtils } from '@mediapipe/tasks-vision'
import kNear from './knear.js'
import './App.css'
import './SimulatorPage.css'

// Stoplicht kleuren en gebaren
const TRAFFIC_LIGHTS = {
  stop: { color: 'red', label: 'STOP', icon: '✋', instruction: 'Stoppen!' },
  hurry: { color: 'orange', label: 'HAASTEN', icon: '✌️', instruction: 'Gas geven!' },
  go: { color: 'green', label: 'RIJDEN', icon: '👍', instruction: 'Doorrijden!' }
}

function SimulatorPage({ onBack }) {
  // State
  const [isModelLoaded, setIsModelLoaded] = useState(false)
  const [isWebcamRunning, setIsWebcamRunning] = useState(false)
  const [trainingData, setTrainingData] = useState(null)
  const [activeLight, setActiveLight] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [currentSpeed, setCurrentSpeed] = useState(0)
  const [currentScenario, setCurrentScenario] = useState(0)
  const [userAnswer, setUserAnswer] = useState(null)
  const [answerLocked, setAnswerLocked] = useState(false)
  const [showFeedback, setShowFeedback] = useState(false)
  const [score, setScore] = useState(0)
  const [testCompleted, setTestCompleted] = useState(false)
  
  // Steering wheel state
  const [steeringAngle, setSteeringAngle] = useState(0)
  const [isDragging, setIsDragging] = useState(false)

  // Refs
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const handLandmarkerRef = useRef(null)
  const drawingUtilsRef = useRef(null)
  const animationFrameRef = useRef(null)
  const lastVideoTimeRef = useRef(-1)
  const knnRef = useRef(null)
  const steeringWheelRef = useRef(null)
  const wheelOuterRef = useRef(null)
  const lastMouseAngleRef = useRef(0)

  // Verkeerssituaties met afbeeldingen
  const scenarios = [
    {
      id: 1,
      image: '/Situatie-1.png',
      description: 'STOP bord met voetganger',
      correctAnswer: 'stop'
    },
    {
      id: 2,
      image: '/Situatie-2.png',
      description: 'Oranje stoplicht',
      correctAnswer: 'hurry'
    },
    {
      id: 3,
      image: '/Situatie-3.png',
      description: 'Zebrapad met voetgangers',
      correctAnswer: 'stop'
    },
    {
      id: 4,
      image: '/Situatie-4.png',
      description: 'Groen stoplicht',
      correctAnswer: 'go'
    },
    {
      id: 5,
      image: '/Situatie-5.png',
      description: 'Voetganger bij zebrapad',
      correctAnswer: 'stop'
    }
  ]

  // Flatten landmarks helper
  const flattenLandmarks = (landmarks) => {
    const flattened = []
    for (const landmark of landmarks) {
      flattened.push(landmark.x, landmark.y, landmark.z)
    }
    return flattened
  }

  // Initialize MediaPipe
  useEffect(() => {
    async function initializeHandLandmarker() {
      try {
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
        setIsModelLoaded(true)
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

  // Hand detection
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

        drawingUtilsRef.current.drawConnectors(
          landmarks,
          HandLandmarker.HAND_CONNECTIONS,
          { color: "#ffffff", lineWidth: 2 }
        )
        drawingUtilsRef.current.drawLandmarks(
          landmarks,
          { color: "#fbbf24", fillColor: "#fbbf24", lineWidth: 1, radius: 3 }
        )

        // Voorspel met KNN als data geladen is
        if (trainingData && knnRef.current) {
          const flattened = flattenLandmarks(landmarks)
          const result = knnRef.current.classify(flattened)
          setPrediction(result)
          setActiveLight(result)
          // Alleen userAnswer updaten als antwoord nog niet gelockt is
        }
      } else {
        if (trainingData) {
          setPrediction(null)
        }
      }
    }

    animationFrameRef.current = requestAnimationFrame(detectHands)
  }, [isWebcamRunning, trainingData])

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

  // Speedmeter animation
  useEffect(() => {
    let targetSpeed = 0
    let speedStep = 2
    
    if (activeLight === 'go') {
      targetSpeed = 80
      speedStep = 3
    } else if (activeLight === 'hurry') {
      targetSpeed = 85
      speedStep = 5
    } else if (activeLight === 'stop') {
      targetSpeed = 0
      speedStep = 4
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

  // Steering wheel functions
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
    
    setSteeringAngle(prev => {
      let newAngle = prev + deltaAngle
      newAngle = Math.max(-180, Math.min(180, newAngle))
      return newAngle
    })
    
    lastMouseAngleRef.current = currentAngle
  }

  // Global mouse listeners for steering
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

  // Steering wheel return to center
  useEffect(() => {
    if (isDragging || steeringAngle === 0) return
    
    const returnInterval = setInterval(() => {
      setSteeringAngle(prev => {
        if (Math.abs(prev) <= 5) {
          return 0
        }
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

  // Update steering wheel rotation via DOM
  useEffect(() => {
    if (wheelOuterRef.current) {
      wheelOuterRef.current.style.transform = `rotate(${steeringAngle}deg)`
    }
  }, [steeringAngle])

  // Webcam toggle
  const toggleWebcam = async () => {
    if (isWebcamRunning) {
      const stream = videoRef.current?.srcObject
      if (stream) {
        stream.getTracks().forEach(track => track.stop())
      }
      setIsWebcamRunning(false)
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

  // JSON import
  const importTrainingData = (event) => {
    const file = event.target.files[0]
    if (!file) return

    const reader = new FileReader()
    reader.onload = (e) => {
      try {
        const imported = JSON.parse(e.target.result)
        if (!Array.isArray(imported)) throw new Error("Ongeldige data")
        
        // Bouw KNN model
        const knn = new kNear(3)
        for (const item of imported) {
          knn.learn(item.pose, item.label)
        }
        knnRef.current = knn
        setTrainingData(imported)
        
        alert(`✅ ${imported.length} samples geladen! Je kunt nu gebaren maken.`)
      } catch (error) {
        alert("Fout bij importeren: " + error.message)
      }
    }
    reader.readAsText(file)
    event.target.value = ''
  }

  // Selecteer huidig gebaar als antwoord
  const selectAnswer = () => {
    if (!prediction) {
      alert("Maak eerst een gebaar voor de camera!")
      return
    }
    setUserAnswer(prediction)
    setAnswerLocked(true)
  }

  // Reset antwoord selectie
  const resetAnswer = () => {
    setUserAnswer(null)
    setAnswerLocked(false)
  }

  // Confirm antwoord
  const confirmAnswer = () => {
    if (!userAnswer || !answerLocked) {
      alert("Selecteer eerst een antwoord!")
      return
    }
    
    const scenario = scenarios[currentScenario]
    const isCorrect = userAnswer === scenario.correctAnswer
    
    // Update score als correct
    if (isCorrect) {
      setScore(prev => prev + 1)
    }
    
    setShowFeedback(true)
    
    setTimeout(() => {
      setShowFeedback(false)
      if (currentScenario < scenarios.length - 1) {
        setCurrentScenario(prev => prev + 1)
      } else {
        // Test is klaar, toon eindscherm
        setTestCompleted(true)
      }
      setUserAnswer(null)
      setAnswerLocked(false)
    }, 2000)
  }

  // Herstart de test
  const restartTest = () => {
    setCurrentScenario(0)
    setScore(0)
    setTestCompleted(false)
    setUserAnswer(null)
    setAnswerLocked(false)
    setShowFeedback(false)
  }

  const currentScenarioData = scenarios[currentScenario]

  return (
    <div className="app traffic-app simulator-page">
      {/* Header */}
      <header className="header">
        <button className="back-btn" onClick={onBack}>
          ← Terug naar Theorie
        </button>
        <h1>🚘🕹️ Praktijk Simulator</h1>
        <div className="header-spacer"></div>
      </header>

      <main className="main two-column-layout">
        {/* Eindscherm wanneer test klaar is */}
        {testCompleted ? (
          <div className="test-results-screen">
            <div className="results-card">
              <h2>🏁 Test Voltooid!</h2>
              
              <div className="score-display">
                <div className="score-circle">
                  <span className="score-number">{score}</span>
                  <span className="score-total">/ {scenarios.length}</span>
                </div>
              </div>

              <div className="score-percentage">
                {Math.round((score / scenarios.length) * 100)}% correct
              </div>

              <div className={`score-message ${score === scenarios.length ? 'perfect' : score >= scenarios.length * 0.6 ? 'good' : 'needs-practice'}`}>
                {score === scenarios.length ? (
                  <>🏆 Perfect! Alle situaties correct!</>
                ) : score >= scenarios.length * 0.8 ? (
                  <>🌟 Uitstekend! Goed gedaan!</>
                ) : score >= scenarios.length * 0.6 ? (
                  <>👍 Goed! Blijf oefenen!</>
                ) : (
                  <>📚 Blijf oefenen, je kunt het!</>
                )}
              </div>

              <div className="results-actions">
                <button className="restart-btn" onClick={restartTest}>
                  🔄 Opnieuw proberen
                </button>
                <button className="back-to-theory-btn" onClick={onBack}>
                  📚 Terug naar Theorie
                </button>
              </div>
            </div>
          </div>
        ) : (
        <>
        {/* Linker kolom: Auto */}
        <div className="left-column">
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
                  <span className="car-brand">🚘🕹️ PRAKTIJK</span>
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
                  {activeLight && (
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
        </div>

        {/* Rechter kolom: Scenarios */}
        <div className="right-column">
          {/* JSON Import */}
          <div className="sim-panel panel">
            <h2>📁 Training Data Laden</h2>
            <label className={`sim-import-btn ${trainingData ? 'loaded' : ''}`}>
              {trainingData ? `✅ ${trainingData.length} samples geladen` : '📤 Selecteer JSON bestand'}
              <input type="file" accept=".json" onChange={importTrainingData} hidden />
            </label>
            {!trainingData && (
              <p className="sim-hint">Upload je getrainde JSON om te beginnen</p>
            )}
          </div>

          {/* Verkeerssituatie */}
          <div className="sim-panel panel scenario-panel">
            <h2>🚦 Verkeerssituatie {currentScenario + 1}/{scenarios.length}</h2>
            
            <div className="scenario-image">
              <img src={currentScenarioData.image} alt={currentScenarioData.description} />
            </div>
            <p className="scenario-description">{currentScenarioData.description}</p>

            {/* Live gebaar detectie */}
            <div className="current-gesture">
              <h3>Live detectie:</h3>
              {prediction ? (
                <div className={`gesture-display ${prediction}`}>
                  <span className="gesture-icon">{TRAFFIC_LIGHTS[prediction].icon}</span>
                  <span className="gesture-label">{TRAFFIC_LIGHTS[prediction].label}</span>
                </div>
              ) : (
                <p className="no-gesture">Maak een gebaar voor de camera...</p>
              )}
              {prediction && !answerLocked && (
                <button className="select-answer-btn" onClick={selectAnswer}>
                  ✓ Selecteer dit antwoord
                </button>
              )}
            </div>

            {/* Geselecteerd antwoord */}
            {answerLocked && userAnswer && (
              <div className="selected-answer">
                <h3>Jouw antwoord:</h3>
                <div className={`gesture-display ${userAnswer} locked`}>
                  <span className="gesture-icon">{TRAFFIC_LIGHTS[userAnswer].icon}</span>
                  <span className="gesture-label">{TRAFFIC_LIGHTS[userAnswer].label}</span>
                  <span className="locked-badge">🔒</span>
                </div>
                <button className="reset-answer-btn" onClick={resetAnswer}>
                  ↩ Opnieuw kiezen
                </button>
              </div>
            )}

            {/* Feedback */}
            {showFeedback && (
              <div className={`feedback ${userAnswer === currentScenarioData.correctAnswer ? 'correct' : 'incorrect'}`}>
                {userAnswer === currentScenarioData.correctAnswer ? (
                  <>✅ Correct!</>
                ) : (
                  <>❌ Fout! Het juiste antwoord was: {TRAFFIC_LIGHTS[currentScenarioData.correctAnswer].label}</>
                )}
              </div>
            )}

            {/* Confirm knop */}
            <button 
              className="confirm-btn"
              onClick={confirmAnswer}
              disabled={!answerLocked || !trainingData || showFeedback}
            >
              ✓ Bevestig Antwoord
            </button>
          </div>
        </div>
        </>
        )}
      </main>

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

export default SimulatorPage
