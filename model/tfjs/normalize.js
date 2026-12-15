// Turn MediaPipe's 21 hand landmarks into the 63 numbers the model expects.
// Must match normalize_landmarks() in prepare_data.py / record_signs.py.
// landmarks: array of 21 {x, y, z} from HandLandmarker (results.landmarks[0]).
export function normalizeLandmarks(landmarks) {
  const wx = landmarks[0].x, wy = landmarks[0].y, wz = landmarks[0].z;
  const pts = landmarks.map(p => [p.x - wx, p.y - wy, p.z - wz]);
  let scale = 0;
  for (const [x, y] of pts) scale = Math.max(scale, Math.hypot(x, y));
  if (scale === 0) scale = 1;
  return pts.flatMap(([x, y, z]) => [x / scale, y / scale, z / scale]);
}

// Example:
//   const model = await tf.loadLayersModel('model/tfjs/model.json');
//   const labels = await (await fetch('model/tfjs/labels.json')).json();
//   const probs = model.predict(tf.tensor2d([normalizeLandmarks(hand)])).dataSync();
//   const best = probs.indexOf(Math.max(...probs));  // labels[best], confidence probs[best]
