Attribute VB_Name = "ValidationFunctions"
Option Explicit
' =====================================================================================================
' Alpha Foundry - validation functions for the Excel workbook (Deliverable 5)
'   RankIC(scores, returns)               Spearman rank correlation (average ranks for ties)
'   DecileOf(value, universe, [n=10])     decile 1 (lowest) .. n (highest); same rule as pandas qcut on ranks
'   ShortlistFlag(value, universe, [N=10]) 1 if the value is among the top N of the universe, else 0
'   SelfTest                              run once to check the three functions on tiny known examples
' HOW TO INSTALL:  Alt+F11 -> File -> Import File... -> choose this .bas -> close the editor ->
'                  File -> Save As -> "Excel Macro-Enabled Workbook (*.xlsm)".  Then e.g.  =RankIC(B5:B44, C5:C44)
' =====================================================================================================

Private Function IsNumRaw(x As Variant) As Boolean
    IsNumRaw = False
    If IsError(x) Then Exit Function
    If IsEmpty(x) Then Exit Function
    If VarType(x) = vbString Then Exit Function
    IsNumRaw = IsNumeric(x)
End Function

Private Sub ToArray(rng As Range, v() As Double, ByRef n As Long)
    Dim i As Long, x As Variant
    n = 0
    ReDim v(1 To rng.Cells.Count)
    For i = 1 To rng.Cells.Count
        x = rng.Cells(i).Value
        If IsNumRaw(x) Then
            n = n + 1
            v(n) = CDbl(x)
        End If
    Next i
End Sub

Private Function AvgRank(v() As Double, n As Long) As Double()
    Dim r() As Double, i As Long, j As Long, less As Long, eq As Long
    ReDim r(1 To n)
    For i = 1 To n
        less = 0: eq = 0
        For j = 1 To n
            If v(j) < v(i) Then
                less = less + 1
            ElseIf v(j) = v(i) Then
                eq = eq + 1
            End If
        Next j
        r(i) = less + (eq + 1) / 2
    Next i
    AvgRank = r
End Function

Public Function RankIC(scores As Range, returns As Range) As Variant
    Dim a() As Double, b() As Double, ra() As Double, rb() As Double
    Dim i As Long, n As Long, x As Variant, y As Variant
    Dim m As Double, sxy As Double, sxx As Double, syy As Double
    If scores.Cells.Count <> returns.Cells.Count Then
        RankIC = CVErr(xlErrValue): Exit Function
    End If
    ReDim a(1 To scores.Cells.Count): ReDim b(1 To scores.Cells.Count)
    For i = 1 To scores.Cells.Count            ' keep only pairs where BOTH cells are numbers
        x = scores.Cells(i).Value: y = returns.Cells(i).Value
        If IsNumRaw(x) Then
            If IsNumRaw(y) Then
                n = n + 1: a(n) = CDbl(x): b(n) = CDbl(y)
            End If
        End If
    Next i
    If n < 3 Then
        RankIC = CVErr(xlErrNA): Exit Function
    End If
    ReDim Preserve a(1 To n): ReDim Preserve b(1 To n)
    ra = AvgRank(a, n): rb = AvgRank(b, n)
    m = (n + 1) / 2
    For i = 1 To n
        sxy = sxy + (ra(i) - m) * (rb(i) - m)
        sxx = sxx + (ra(i) - m) ^ 2
        syy = syy + (rb(i) - m) ^ 2
    Next i
    If sxx = 0 Or syy = 0 Then
        RankIC = CVErr(xlErrDiv0)
    Else
        RankIC = sxy / Sqr(sxx * syy)
    End If
End Function

Public Function DecileOf(value As Double, universe As Range, Optional nDeciles As Long = 10) As Variant
    Dim v() As Double, n As Long, i As Long, less As Long, r As Long
    Call ToArray(universe, v, n)
    If n < 2 Then
        DecileOf = CVErr(xlErrNA): Exit Function
    End If
    For i = 1 To n
        If v(i) < value Then less = less + 1
    Next i
    r = less + 1                               ' rank, 1 = lowest (ties share the lowest rank)
    DecileOf = Application.WorksheetFunction.Max(1, -Int(-((r - 1) * nDeciles / (n - 1))))   ' ceiling
End Function

Public Function ShortlistFlag(value As Double, universe As Range, Optional topN As Long = 10) As Variant
    Dim v() As Double, n As Long, i As Long, above As Long
    Call ToArray(universe, v, n)
    If n < 1 Then
        ShortlistFlag = CVErr(xlErrNA): Exit Function
    End If
    For i = 1 To n
        If v(i) > value Then above = above + 1
    Next i
    If above + 1 <= topN Then ShortlistFlag = 1 Else ShortlistFlag = 0
End Function

Public Sub SelfTest()
    Dim ws As Worksheet, i As Long, msg As String, ok As Boolean
    Dim ic As Variant, d10 As Variant, d1 As Variant, f1 As Variant, f2 As Variant
    Set ws = ThisWorkbook.Worksheets.Add
    ws.Name = "VBA_SelfTest_tmp"
    For i = 1 To 5: ws.Cells(i, 1).Value = i: Next i                       ' x = 1..5
    ws.Cells(1, 2).Value = 2: ws.Cells(2, 2).Value = 1: ws.Cells(3, 2).Value = 4
    ws.Cells(4, 2).Value = 3: ws.Cells(5, 2).Value = 5                     ' y = 2,1,4,3,5  -> Spearman 0.8
    For i = 1 To 10: ws.Cells(i, 4).Value = i: Next i                      ' universe 1..10
    ic = RankIC(ws.Range("A1:A5"), ws.Range("B1:B5"))
    d10 = DecileOf(10#, ws.Range("D1:D10")): d1 = DecileOf(1#, ws.Range("D1:D10"))
    f1 = ShortlistFlag(10#, ws.Range("D1:D10"), 3): f2 = ShortlistFlag(5#, ws.Range("D1:D10"), 3)
    ok = (Abs(ic - 0.8) < 0.000000001) And d10 = 10 And d1 = 1 And f1 = 1 And f2 = 0
    msg = "RankIC (expect 0.8): " & ic & vbCrLf & "DecileOf 10 / 1 (expect 10 / 1): " & d10 & " / " & d1 & vbCrLf & _
          "ShortlistFlag top-3: value 10 -> " & f1 & " (expect 1), value 5 -> " & f2 & " (expect 0)" & vbCrLf & vbCrLf & _
          IIf(ok, "ALL TESTS PASSED", "SOMETHING FAILED")
    Application.DisplayAlerts = False: ws.Delete: Application.DisplayAlerts = True
    MsgBox msg
End Sub
